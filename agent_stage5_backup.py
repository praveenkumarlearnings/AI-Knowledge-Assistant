import os
import re
import hashlib
import tempfile

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

CHROMA_DIR = "chroma_db/multi_document"
COLLECTION_NAME = "knowledge_assistant"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FINAL_TOP_K = 4
RERANK_CANDIDATE_K = 12
RETRIEVAL_TOP_K = 8

RRF_CONSTANT = 60

DEBUG_RETRIEVAL = True

_reranker = None


# =====================================================
# 2. LOAD CROSS-ENCODER
# =====================================================

def get_reranker():
    global _reranker

    if _reranker is None:
        print("Loading Cross-Encoder reranker...")

        _reranker = CrossEncoder(
            RERANKER_MODEL,
            device="cpu"
        )

        print("Cross-Encoder loaded successfully.")

    return _reranker


# =====================================================
# 3. TOKENIZATION
# =====================================================

def tokenize_text(text: str):
    """
    Normalize text for BM25 keyword retrieval.
    """

    tokens = re.findall(r"\w+", text.lower())

    synonyms = {
        "start": ["joined", "joining", "began"],
        "job": ["employment", "position", "role"],
        "when": ["date", "month", "year"],
    }

    expanded_tokens = list(tokens)

    for token in tokens:
        expanded_tokens.extend(
            synonyms.get(token, [])
        )

    return expanded_tokens


# =====================================================
# 4. INITIALIZE CHROMADB
# =====================================================

def get_vector_store(api_key: str):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )


# =====================================================
# 5. LOAD ALL INDEXED CHUNKS
# =====================================================

def load_all_chunks(vector_store):

    data = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    chunks = []

    for content, metadata in zip(
        documents,
        metadatas
    ):

        if not content:
            continue

        chunks.append(
            Document(
                page_content=content,
                metadata=metadata or {}
            )
        )

    return chunks


# =====================================================
# 6. BUILD BM25 INDEX
# =====================================================

def build_bm25_index(chunks):

    if not chunks:
        raise ValueError(
            "No documents are indexed in ChromaDB."
        )

    tokenized_chunks = [
        tokenize_text(chunk.page_content)
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_chunks)


# =====================================================
# 7. CHUNK ID HELPER
# =====================================================

def get_chunk_id(doc):

    return str(
        doc.metadata.get("chunk_id")
        or doc.metadata.get("document_id")
        or doc.metadata.get("id")
        or id(doc)
    )


# =====================================================
# 8. DEBUG HELPER
# =====================================================

def print_ranking(title, documents, scores=None):

    if not DEBUG_RETRIEVAL:
        return

    print(f"\n--- {title} ---")

    for rank, doc in enumerate(
        documents,
        start=1
    ):

        details = (
            f"{rank}. "
            f"Source: {doc.metadata.get('source')} | "
            f"Page: {doc.metadata.get('page')} | "
            f"Chunk: {get_chunk_id(doc)}"
        )

        if scores is not None:
            details += (
                f" | Score: {float(scores[rank - 1]):.6f}"
            )

        print(details)


# =====================================================
# 9. RECIPROCAL RANK FUSION HELPER
# =====================================================

def reciprocal_rank_fusion(
    ranked_lists,
    rrf_constant=RRF_CONSTANT
):
    """
    Combine multiple ranked document lists using RRF.

    Each ranked list contains documents ordered from
    most relevant to least relevant.

    RRF formula:

        RRF score = 1 / (constant + rank)

    Returns:
        fused_scores: Dictionary of chunk ID and score.
        documents: Dictionary of chunk ID and Document.
    """

    fused_scores = {}
    documents = {}

    for ranked_documents in ranked_lists:

        for rank, doc in enumerate(
            ranked_documents,
            start=1
        ):

            chunk_id = get_chunk_id(doc)

            score = 1 / (
                rrf_constant + rank
            )

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0)
                + score
            )

            documents[chunk_id] = doc

    return fused_scores, documents


# =====================================================
# 10. HYBRID SEARCH
# =====================================================

def hybrid_search(
    question: str,
    vector_store,
    bm25,
    chunks,
    k=FINAL_TOP_K,
    candidate_k=RERANK_CANDIDATE_K,
    reranker=None,
    source_filter=None,
    return_scores=False,
    retrieval_mode="full"
):
    """
    Retrieval modes:

    1. chroma:
       ChromaDB semantic search only.

    2. hybrid:
       ChromaDB + BM25 + initial RRF.

    3. full:
       ChromaDB + BM25 + initial RRF
       + CrossEncoder + final rank-based RRF.

    return_scores=True:
       Returns (Document, score) tuples.

       For chroma: reciprocal rank score.
       For hybrid: initial RRF score.
       For full: final RRF score.
    """

    # -------------------------------------------------
    # A. INPUT VALIDATION
    # -------------------------------------------------

    if not chunks:
        return []

    if k <= 0 or candidate_k <= 0:
        return []

    if retrieval_mode not in [
        "chroma",
        "hybrid",
        "full"
    ]:
        raise ValueError(
            "retrieval_mode must be 'chroma', "
            "'hybrid', or 'full'."
        )

    if isinstance(source_filter, str):
        source_filter = source_filter.strip() or None

    # -------------------------------------------------
    # B. SOURCE FILTER
    # -------------------------------------------------

    eligible_indices = [
        index
        for index, doc in enumerate(chunks)
        if (
            not source_filter
            or doc.metadata.get("source") == source_filter
        )
    ]

    if not eligible_indices:
        return []

    eligible_chunks = [
        chunks[index]
        for index in eligible_indices
    ]

    if DEBUG_RETRIEVAL:
        print("\n========== RETRIEVAL DEBUG ==========")
        print("Question:", question)
        print("Retrieval mode:", retrieval_mode)
        print("Source filter:", source_filter)
        print("Eligible chunks:", len(eligible_chunks))

    # -------------------------------------------------
    # C. CHROMADB SEMANTIC SEARCH
    # -------------------------------------------------

    search_kwargs = {
        "query": question,
        "k": min(
            RETRIEVAL_TOP_K,
            len(eligible_chunks)
        )
    }

    if source_filter:
        search_kwargs["filter"] = {
            "source": source_filter
        }

    vector_results = vector_store.similarity_search(
        **search_kwargs
    )

    print_ranking(
        "CHROMA RESULTS",
        vector_results
    )

    # -------------------------------------------------
    # D. CHROMA-ONLY EXPERIMENT
    # -------------------------------------------------

    if retrieval_mode == "chroma":

        top_results = [
            (doc, 1 / rank)
            for rank, doc in enumerate(
                vector_results[:k],
                start=1
            )
        ]

        if return_scores:
            return top_results

        return [
            doc for doc, score in top_results
        ]

    # -------------------------------------------------
    # E. BM25 KEYWORD SEARCH
    # -------------------------------------------------

    query_tokens = tokenize_text(question)

    bm25_scores = bm25.get_scores(
        query_tokens
    )

    bm25_indices = sorted(
        eligible_indices,
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    bm25_indices = [
        index
        for index in bm25_indices
        if bm25_scores[index] > 0
    ][:RETRIEVAL_TOP_K]

    bm25_results = [
        chunks[index]
        for index in bm25_indices
    ]

    print_ranking(
        "BM25 RESULTS",
        bm25_results,
        [
            bm25_scores[index]
            for index in bm25_indices
        ]
    )

    # -------------------------------------------------
    # F. INITIAL RRF FUSION
    # -------------------------------------------------

    initial_rrf_scores, retrieved_documents = (
        reciprocal_rank_fusion(
            ranked_lists=[
                vector_results,
                bm25_results
            ]
        )
    )

    ranked_chunk_ids = sorted(
        initial_rrf_scores,
        key=lambda chunk_id: initial_rrf_scores[chunk_id],
        reverse=True
    )

    candidate_limit = min(
        candidate_k,
        len(ranked_chunk_ids)
    )

    candidate_ids = ranked_chunk_ids[
        :candidate_limit
    ]

    candidate_documents = [
        retrieved_documents[chunk_id]
        for chunk_id in candidate_ids
    ]

    initial_candidate_scores = {
        chunk_id: initial_rrf_scores[chunk_id]
        for chunk_id in candidate_ids
    }

    print_ranking(
        "INITIAL RRF CANDIDATES",
        candidate_documents
    )

    # -------------------------------------------------
    # G. HYBRID-ONLY EXPERIMENT
    # -------------------------------------------------

    if retrieval_mode == "hybrid":

        top_results = [
            (
                doc,
                initial_candidate_scores[
                    get_chunk_id(doc)
                ]
            )
            for doc in candidate_documents[:k]
        ]

        if return_scores:
            return top_results

        return [
            doc for doc, score in top_results
        ]

    if not candidate_documents:
        return []

    # -------------------------------------------------
    # H. CROSS-ENCODER RERANKING
    # -------------------------------------------------

    if reranker is None:
        reranker = get_reranker()

    pairs = [
        (
            question,
            doc.page_content
        )
        for doc in candidate_documents
    ]

    relevance_scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    crossencoder_results = list(
        zip(
            candidate_documents,
            relevance_scores
        )
    )

    crossencoder_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    crossencoder_ranked_documents = [
        doc
        for doc, score in crossencoder_results
    ]

    print_ranking(
        "CROSS-ENCODER RANKING",
        crossencoder_ranked_documents,
        [
            score
            for doc, score in crossencoder_results
        ]
    )

    # -------------------------------------------------
    # I. FINAL RRF FUSION
    # -------------------------------------------------

    # Combine:
    #
    # 1. Initial RRF ranking
    # 2. CrossEncoder ranking
    #
    # Both lists contribute through their ranks.
    # Raw CrossEncoder scores are not directly added
    # to RRF scores because they are different scales.

    initial_ranked_documents = candidate_documents

    final_rrf_scores, final_documents = (
        reciprocal_rank_fusion(
            ranked_lists=[
                initial_ranked_documents,
                crossencoder_ranked_documents
            ]
        )
    )

    final_ranked_ids = sorted(
        final_rrf_scores,
        key=lambda chunk_id: final_rrf_scores[chunk_id],
        reverse=True
    )

    top_results = [
        (
            final_documents[chunk_id],
            final_rrf_scores[chunk_id]
        )
        for chunk_id in final_ranked_ids[:k]
    ]

    # -------------------------------------------------
    # J. FINAL DEBUG OUTPUT
    # -------------------------------------------------

    if DEBUG_RETRIEVAL:

        crossencoder_score_lookup = {
            get_chunk_id(doc): float(score)
            for doc, score in crossencoder_results
        }

        print("\n--- FINAL RETRIEVED CHUNKS ---")

        for rank, (doc, score) in enumerate(
            top_results,
            start=1
        ):

            chunk_id = get_chunk_id(doc)

            print(
                rank,
                "| Source:", doc.metadata.get("source"),
                "| Page:", doc.metadata.get("page"),
                "| Chunk:", chunk_id,
                "| CrossEncoder:",
                round(
                    crossencoder_score_lookup.get(
                        chunk_id,
                        0
                    ),
                    4
                ),
                "| Initial RRF:",
                round(
                    initial_candidate_scores.get(
                        chunk_id,
                        0
                    ),
                    6
                ),
                "| Final RRF:",
                round(float(score), 6)
            )

        print("========================================\n")

    # -------------------------------------------------
    # K. RETURN RESULTS
    # -------------------------------------------------

    if return_scores:
        return top_results

    return [
        doc
        for doc, score in top_results
    ]


# =====================================================
# 11. PROCESS MULTIPLE PDF DOCUMENTS
# =====================================================

def create_multi_pdf_agent(uploaded_files):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing in your .env file."
        )

    if not uploaded_files:
        raise ValueError(
            "Please upload at least one PDF."
        )

    vector_store = get_vector_store(api_key)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    new_chunks_added = 0

    # -------------------------------------------------
    # A. PROCESS EACH PDF
    # -------------------------------------------------

    for uploaded_file in uploaded_files:

        print(
            f"\nProcessing PDF: {uploaded_file.name}"
        )

        pdf_bytes = uploaded_file.getvalue()

        if not pdf_bytes:
            raise ValueError(
                f"{uploaded_file.name} is empty."
            )

        document_id = hashlib.sha256(
            pdf_bytes
        ).hexdigest()[:16]

        pdf_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(pdf_bytes)
                pdf_path = temp_file.name

            loader = PyPDFLoader(pdf_path)

            pages = loader.load()

            if not pages:
                raise ValueError(
                    f"No readable pages in {uploaded_file.name}."
                )

            document_chunks = splitter.split_documents(
                pages
            )

            if not document_chunks:
                raise ValueError(
                    f"No text extracted from {uploaded_file.name}."
                )

            for index, chunk in enumerate(document_chunks):

                chunk_id = f"{document_id}_{index}"

                chunk.metadata["document_id"] = document_id
                chunk.metadata["source"] = uploaded_file.name
                chunk.metadata["chunk_id"] = chunk_id

                page = chunk.metadata.get("page")

                if isinstance(page, int):
                    chunk.metadata["page"] = page + 1

            existing_data = vector_store.get()

            existing_ids = set(
                existing_data.get("ids", [])
            )

            new_documents = []
            new_ids = []

            for chunk in document_chunks:

                chunk_id = chunk.metadata["chunk_id"]

                if chunk_id not in existing_ids:

                    new_documents.append(chunk)
                    new_ids.append(chunk_id)

            if new_documents:

                vector_store.add_documents(
                    documents=new_documents,
                    ids=new_ids
                )

                new_chunks_added += len(new_documents)

            print(
                f"Processed {uploaded_file.name}: "
                f"{len(document_chunks)} chunks, "
                f"{len(new_documents)} new chunks."
            )

        finally:

            if pdf_path and os.path.exists(pdf_path):
                os.remove(pdf_path)

    # -------------------------------------------------
    # B. LOAD COMPLETE KNOWLEDGE BASE
    # -------------------------------------------------

    all_chunks = load_all_chunks(
        vector_store
    )

    if not all_chunks:
        raise ValueError(
            "No documents are available in the knowledge base."
        )

    # -------------------------------------------------
    # C. BUILD BM25
    # -------------------------------------------------

    bm25 = build_bm25_index(
        all_chunks
    )

    # -------------------------------------------------
    # D. LOAD RERANKER
    # -------------------------------------------------

    reranker = get_reranker()

    # -------------------------------------------------
    # E. DOCUMENT SEARCH TOOL
    # -------------------------------------------------

    @tool
    def search_documents(
        question: str,
        source_name: str = ""
    ) -> str:
        """
        Search the shared knowledge base.

        Use source_name to filter by an exact PDF filename.
        Leave source_name empty to search all indexed PDFs.
        """

        results = hybrid_search(
            question=question,
            vector_store=vector_store,
            bm25=bm25,
            chunks=all_chunks,
            k=FINAL_TOP_K,
            candidate_k=RERANK_CANDIDATE_K,
            reranker=reranker,
            source_filter=source_name,
            retrieval_mode="full"
        )

        if not results:
            return (
                "No relevant information was found. "
                "Check the question or requested source filename."
            )

        context = []

        for doc in results:

            source = doc.metadata.get(
                "source",
                "Unknown source"
            )

            page = doc.metadata.get(
                "page",
                "Unknown"
            )

            context.append(
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content:\n{doc.page_content}"
            )

        return "\n\n".join(context)

    # -------------------------------------------------
    # F. CREATE GEMINI AGENT
    # -------------------------------------------------

    agent = create_agent(
        model="google_genai:gemini-3.5-flash-lite",
        tools=[search_documents],
        system_prompt="""
You are an intelligent Multi-Document Question Answering AI Agent.

You have access to a shared knowledge base containing multiple PDFs.

INSTRUCTIONS:

1. For document-related questions, always use the
   search_documents tool.

2. Search across all indexed PDFs unless the user
   specifies an exact PDF filename.

3. Use source_name to filter by an exact filename
   when the user requests a particular document.

4. Base answers on retrieved document content.

5. Never invent facts or information.

6. If the answer is not available in the retrieved
   documents, clearly state that you could not find it.

7. Mention the source filename and page number
   for factual claims whenever available.

8. When multiple documents contain relevant information,
   combine their information carefully and identify
   which document supports each point.

9. Do not claim that a skill or technology is required
   unless the retrieved content supports that claim.

10. Provide clear, structured and understandable answers.
"""
    )

    # -------------------------------------------------
    # G. INDEX INFORMATION
    # -------------------------------------------------

    indexed_document_names = sorted({
        doc.metadata.get(
            "source",
            "Unknown"
        )
        for doc in all_chunks
    })

    print("\nKnowledge base initialization complete.")
    print("Total indexed chunks:", len(all_chunks))
    print("New chunks added:", new_chunks_added)
    print("Indexed documents:", indexed_document_names)

    return (
        agent,
        len(all_chunks),
        indexed_document_names
    )


# =====================================================
# 12. CHAT WITH MULTI-DOCUMENT AGENT
# =====================================================

def chat_with_pdf(agent, question: str):

    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    })

    messages = result.get("messages", [])

    if not messages:
        return "I couldn't generate a response."

    content = messages[-1].content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    text_parts.append(
                        item.get("text", "")
                    )

        return "\n".join(text_parts)

    return "I couldn't generate a response."