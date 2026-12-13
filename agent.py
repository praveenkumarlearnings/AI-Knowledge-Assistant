
import os
import re
import hashlib
import tempfile

from contextvars import ContextVar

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

_retrieved_contexts = ContextVar(
    "retrieved_contexts",
    default=None
)


# =====================================================
# 2. RETRIEVED CONTEXT HELPER
# =====================================================

def get_last_retrieved_context():

    contexts = _retrieved_contexts.get()

    if not contexts:
        return ""

    return "\n\n".join(contexts)


# =====================================================
# 3. LOAD CROSS-ENCODER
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
# 4. TOKENIZATION
# =====================================================

def tokenize_text(text: str):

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
# 5. INITIALIZE CHROMADB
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
# 6. LOAD ALL INDEXED CHUNKS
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
# 7. BUILD BM25 INDEX
# =====================================================

def build_bm25_index(chunks):

    if not chunks:
        raise ValueError(
            "No documents are available to build the BM25 index."
        )

    tokenized_chunks = [
        tokenize_text(chunk.page_content)
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_chunks)


# =====================================================
# 8. CHUNK ID HELPER
# =====================================================

def get_chunk_id(doc):

    return str(
        doc.metadata.get("chunk_id")
        or doc.metadata.get("document_id")
        or doc.metadata.get("id")
        or id(doc)
    )


# =====================================================
# 9. DEBUG HELPER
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
# 10. RECIPROCAL RANK FUSION
# =====================================================

def reciprocal_rank_fusion(
    ranked_lists,
    rrf_constant=RRF_CONSTANT
):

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
# 11. HYBRID SEARCH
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
    document_id_filter=None,
    return_scores=False,
    retrieval_mode="full"
):
    """
    Retrieval modes:

    chroma:
        ChromaDB semantic search only.

    rerank:
        ChromaDB + CrossEncoder.

    hybrid:
        ChromaDB + BM25 + initial RRF.

    full:
        ChromaDB + BM25 + initial RRF
        + CrossEncoder + final RRF.

    document_id_filter:
        Restricts retrieval to specific uploaded PDF IDs.
    """

    # -------------------------------------------------
    # A. INPUT VALIDATION
    # -------------------------------------------------

    if not chunks:
        return []

    if k <= 0 or candidate_k <= 0:
        return []

    valid_modes = [
        "chroma",
        "rerank",
        "hybrid",
        "full"
    ]

    if retrieval_mode not in valid_modes:
        raise ValueError(
            "retrieval_mode must be "
            "'chroma', 'rerank', 'hybrid', or 'full'."
        )

    if isinstance(source_filter, str):
        source_filter = source_filter.strip() or None

    if document_id_filter is not None:
        document_id_filter = set(document_id_filter)

    # -------------------------------------------------
    # B. FILTER ELIGIBLE CHUNKS
    # -------------------------------------------------

    eligible_indices = [
        index
        for index, doc in enumerate(chunks)
        if (
            (
                not source_filter
                or doc.metadata.get("source") == source_filter
            )
            and
            (
                document_id_filter is None
                or doc.metadata.get("document_id") in document_id_filter
            )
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
        print("Document ID filter:", document_id_filter)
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

    # Restrict ChromaDB itself to the uploaded PDFs.
    if document_id_filter is not None:

        search_kwargs["filter"] = {
            "document_id": {
                "$in": list(document_id_filter)
            }
        }

    elif source_filter:

        search_kwargs["filter"] = {
            "source": source_filter
        }

    vector_results = vector_store.similarity_search(
        **search_kwargs
    )

    # Additional defensive filtering.
    if document_id_filter is not None:

        vector_results = [
            doc
            for doc in vector_results
            if doc.metadata.get("document_id") in document_id_filter
        ]

    if source_filter:

        vector_results = [
            doc
            for doc in vector_results
            if doc.metadata.get("source") == source_filter
        ]

    print_ranking(
        "CHROMA RESULTS",
        vector_results
    )

    # -------------------------------------------------
    # D. CHROMA-ONLY RETRIEVAL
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
    # E. CHROMA + CROSS-ENCODER
    # -------------------------------------------------

    if retrieval_mode == "rerank":

        if reranker is None:
            reranker = get_reranker()

        candidate_documents = vector_results[
            :min(candidate_k, len(vector_results))
        ]

        if not candidate_documents:
            return []

        pairs = [
            (question, doc.page_content)
            for doc in candidate_documents
        ]

        relevance_scores = reranker.predict(
            pairs,
            show_progress_bar=False
        )

        reranked_results = sorted(
            zip(
                candidate_documents,
                relevance_scores
            ),
            key=lambda item: float(item[1]),
            reverse=True
        )

        top_results = [
            (doc, float(score))
            for doc, score in reranked_results[:k]
        ]

        if return_scores:
            return top_results

        return [
            doc for doc, score in top_results
        ]

    # -------------------------------------------------
    # F. BM25 KEYWORD SEARCH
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
    # G. INITIAL RRF FUSION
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
    # H. HYBRID-ONLY RETRIEVAL
    # -------------------------------------------------

    if retrieval_mode == "hybrid":

        top_results = [
            (
                doc,
                initial_candidate_scores[get_chunk_id(doc)]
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
    # I. CROSS-ENCODER RERANKING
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
    # J. FINAL RRF FUSION
    # -------------------------------------------------

    final_rrf_scores, final_documents = (
        reciprocal_rank_fusion(
            ranked_lists=[
                candidate_documents,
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
    # K. FINAL DEBUG OUTPUT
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
    # L. RETURN RESULTS
    # -------------------------------------------------

    if return_scores:
        return top_results

    return [
        doc for doc, score in top_results
    ]


# =====================================================
# 12. PROCESS MULTIPLE PDF DOCUMENTS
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

    # IDs belonging only to this upload operation.
    uploaded_document_ids = set()

    # Used for display in the UI.
    uploaded_source_names = set()

    # -------------------------------------------------
    # A. PROCESS EACH UPLOADED PDF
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

        # Content-based document identity.
        document_id = hashlib.sha256(
            pdf_bytes
        ).hexdigest()[:16]

        uploaded_document_ids.add(document_id)
        uploaded_source_names.add(uploaded_file.name)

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

            # Attach metadata to every chunk.
            for index, chunk in enumerate(document_chunks):

                chunk_id = f"{document_id}_{index}"

                chunk.metadata["document_id"] = document_id
                chunk.metadata["source"] = uploaded_file.name
                chunk.metadata["chunk_id"] = chunk_id

                page = chunk.metadata.get("page")

                # PyPDFLoader uses zero-based page numbers.
                if isinstance(page, int):
                    chunk.metadata["page"] = page + 1

            # Check which chunks already exist.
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
    # B. LOAD PERSISTENT KNOWLEDGE BASE
    # -------------------------------------------------

    all_chunks = load_all_chunks(
        vector_store
    )

    if not all_chunks:
        raise ValueError(
            "No documents are available in the knowledge base."
        )

    # -------------------------------------------------
    # C. SCOPE CHUNKS TO CURRENT UPLOAD ONLY
    # -------------------------------------------------

    scoped_chunks = [
        doc
        for doc in all_chunks
        if doc.metadata.get("document_id") in uploaded_document_ids
    ]

    if not scoped_chunks:
        raise ValueError(
            "No chunks found for the currently uploaded PDFs."
        )

    print("\n========== UPLOAD SCOPE ==========")
    print("Uploaded document IDs:", uploaded_document_ids)
    print("Current upload chunk count:", len(scoped_chunks))
    print("==================================")

    # -------------------------------------------------
    # D. BUILD BM25 ONLY FOR CURRENT UPLOAD
    # -------------------------------------------------

    bm25 = build_bm25_index(
        scoped_chunks
    )

    # -------------------------------------------------
    # E. LOAD RERANKER
    # -------------------------------------------------

    reranker = get_reranker()

    # -------------------------------------------------
    # F. DOCUMENT SEARCH TOOL
    # -------------------------------------------------

    @tool
    def search_documents(question: str) -> str:
        """
        Search only the PDFs uploaded in the current session.

        The search includes all PDFs in the current upload,
        but never searches older unrelated indexed PDFs.
        """

        results = hybrid_search(
            question=question,
            vector_store=vector_store,
            bm25=bm25,
            chunks=scoped_chunks,
            k=FINAL_TOP_K,
            candidate_k=RERANK_CANDIDATE_K,
            reranker=reranker,
            document_id_filter=uploaded_document_ids,
            retrieval_mode="full"
        )

        if not results:

            context_text = (
                "No relevant information was found "
                "in the currently uploaded PDFs."
            )

            contexts = _retrieved_contexts.get()

            if contexts is not None:
                contexts.append(context_text)

            return context_text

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

        context_text = "\n\n".join(context)

        # Capture exact retrieved context for evaluation.
        contexts = _retrieved_contexts.get()

        if contexts is not None:
            contexts.append(context_text)

        return context_text

    # -------------------------------------------------
    # G. CREATE GEMINI AGENT
    # -------------------------------------------------

    agent = create_agent(
        model="google_genai:gemini-3.5-flash-lite",
        tools=[search_documents],
        system_prompt="""
You are an intelligent Multi-Document Question Answering AI Agent.

You have access only to the PDFs uploaded in the current session.

INSTRUCTIONS:

1. For document-related questions, always use the
   search_documents tool.

2. Search only the currently uploaded PDFs.

3. Never use information from previously indexed,
   unrelated, or older PDFs.

4. Base every factual answer strictly on retrieved
   document content.

5. Never invent, assume, or infer facts that are not
   explicitly supported by retrieved documents.

6. Before answering, verify that the retrieved evidence
   directly supports the specific information requested.

7. If the requested information is missing, incomplete,
   or not directly supported, clearly refuse to answer.

8. When refusing, respond briefly:
   "I couldn't find sufficient information to answer
   this question in the provided documents."

9. Never reveal unrelated information as a substitute
   for missing information.

10. Never disclose unrelated personal information such as
    phone numbers, email addresses, or contact details
    when refusing an unrelated question.

11. STRICT INFORMATION TYPE MATCHING:

    Answer only when the retrieved evidence matches the
    exact information category requested.

    Examples:
    - Academic grades are not employment performance ratings.
    - Course certificates are not job performance reviews.
    - Candidate contact details are not manager contact details.
    - Job location is not a home address.

    Never provide a different category of information
    as an alternative answer.

    If the exact requested category is unavailable,
    use the standard refusal response.

    Do not mention related facts, alternative records,
    or unrelated personal information when refusing.

12. Mention the source filename and page number for
    factual claims whenever available.

13. If multiple uploaded documents contain conflicting
    information, explain the conflict instead of choosing
    one without justification.

14. If the user asks a general question unrelated to
    uploaded documents, respond appropriately without
    pretending the documents contain the answer.

15. Do not claim that information exists in a PDF unless
    it is supported by the retrieved context.
"""
    )

    # -------------------------------------------------
    # H. INDEX INFORMATION FOR THE UI
    # -------------------------------------------------

    indexed_document_names = sorted(
        uploaded_source_names
    )

    print("\nKnowledge base initialization complete.")
    print("Total chunks in current upload:", len(scoped_chunks))
    print("New chunks added:", new_chunks_added)
    print("Indexed documents:", indexed_document_names)

    return (
        agent,
        len(scoped_chunks),
        indexed_document_names
    )


# =====================================================
# 13. CHAT WITH MULTI-DOCUMENT AGENT
# =====================================================

def chat_with_pdf(agent, question: str):
    """
    Execute the RAG agent for one question.

    A fresh context collector is created for every question.
    """

    _retrieved_contexts.set([])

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


# =====================================================
# 14. MULTI-QUERY RETRIEVAL EXPERIMENT
# =====================================================

def multi_query_search(
    question,
    vector_store,
    k=4,
    candidate_k=12,
):
    """
    Deterministic query expansion experiment.

    Note:
    This function is separate from the main agent search tool.
    """

    search_queries = [question]

    if any(
        term in question.lower()
        for term in [
            "common",
            "between",
            "compare",
            "comparison"
        ]
    ):

        search_queries = [
            (
                "What technical skills, programming languages, "
                "AI/ML knowledge, and analytical competencies "
                "does the candidate possess?"
            ),
            (
                "What technical skills, programming languages, "
                "experience, qualifications, and problem-solving "
                "skills are required in the job description?"
            ),
            question
        ]

    retrieved_documents = {}

    for search_query in search_queries:

        results = vector_store.similarity_search(
            search_query,
            k=candidate_k
        )

        for doc in results:

            chunk_id = doc.metadata.get("chunk_id")

            if chunk_id is None:
                chunk_id = doc.page_content

            if chunk_id not in retrieved_documents:
                retrieved_documents[chunk_id] = doc

    final_documents = list(
        retrieved_documents.values()
    )

    return final_documents[:k]
