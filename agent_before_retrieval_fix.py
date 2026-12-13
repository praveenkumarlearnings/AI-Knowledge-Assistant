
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

_reranker = None


# =====================================================
# 2. LOAD CROSS-ENCODER RERANKER
# =====================================================

def get_reranker():
    """
    Load the CrossEncoder once and reuse it.
    """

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
# 3. TEXT TOKENIZATION
# =====================================================


def tokenize_text(text: str):
    """
    Normalize text and expand common synonyms for BM25 retrieval.
    """
    tokens = re.findall(r"\w+", text.lower())

    synonyms = {
        "start": ["joined", "joining", "began"],
        "job": ["employment", "position", "role"],
        "when": ["date", "month", "year"],
    }

    expanded_tokens = list(tokens)

    for token in tokens:
        expanded_tokens.extend(synonyms.get(token, []))

    return expanded_tokens



# =====================================================
# 4. INITIALIZE CHROMADB
# =====================================================

def get_vector_store(api_key: str):
    """
    Initialize the persistent shared ChromaDB collection.
    """

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store


# =====================================================
# 5. LOAD ALL INDEXED DOCUMENT CHUNKS
# =====================================================

def load_all_chunks(vector_store):
    """
    Load all document chunks and metadata from ChromaDB.
    """

    data = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    chunks = []

    for content, metadata in zip(documents, metadatas):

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
    """
    Build a keyword-search index using all indexed chunks.
    """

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
# 7. HYBRID SEARCH + RRF + CROSS-ENCODER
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
    return_scores=False
):
    """
    Advanced hybrid retrieval pipeline.

    1. ChromaDB semantic search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion
    4. CrossEncoder reranking

    Default:
        Returns a list of Document objects.

    Evaluation:
        When return_scores=True, returns
        (Document, combined RRF score) tuples.
    """

    if not chunks:
        return []

    if k <= 0 or candidate_k <= 0:
        return []

    # -------------------------------------------------
    # A. OPTIONAL SOURCE FILTER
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

    # -------------------------------------------------
    # B. CHROMADB SEMANTIC SEARCH
    # -------------------------------------------------

    search_kwargs = {
        "query": question,
        "k": min(RETRIEVAL_TOP_K, len(eligible_chunks))
    }

    if source_filter:
        search_kwargs["filter"] = {
            "source": source_filter
        }

    vector_results = vector_store.similarity_search(
        **search_kwargs
    )

    # -------------------------------------------------
    # C. BM25 KEYWORD SEARCH
    # -------------------------------------------------

    query_tokens = tokenize_text(question)

    bm25_scores = bm25.get_scores(query_tokens)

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

    # -------------------------------------------------
    # D. RECIPROCAL RANK FUSION
    # -------------------------------------------------

    rrf_scores = {}
    retrieved_documents = {}

    rrf_constant = 60

    # ChromaDB rankings

    for rank, doc in enumerate(vector_results, start=1):

        chunk_id = str(
            doc.metadata.get("chunk_id")
            or doc.metadata.get("document_id")
            or id(doc)
        )

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

    # BM25 rankings

    for rank, doc in enumerate(bm25_results, start=1):

        chunk_id = str(
            doc.metadata.get("chunk_id")
            or doc.metadata.get("document_id")
            or id(doc)
        )

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

    # Rank using combined RRF scores

    ranked_chunk_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    candidate_documents = [
        retrieved_documents[chunk_id]
        for chunk_id in ranked_chunk_ids[:candidate_k]
    ]

    if not candidate_documents:
        return []

    # -------------------------------------------------
    # E. CROSS-ENCODER RERANKING
    # -------------------------------------------------

    
    # -------------------------------------------------
    # E. CROSS-ENCODER RERANKING
    # -------------------------------------------------

    if reranker is None:
        reranker = get_reranker()

    pairs = [
        (question, doc.page_content)
        for doc in candidate_documents
    ]

    relevance_scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    reranked_results = list(
        zip(candidate_documents, relevance_scores)
    )

    reranked_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    # -------------------------------------------------
    # F. COMBINE INITIAL RRF + CROSS-ENCODER RANKINGS
    # -------------------------------------------------

    final_rrf_scores = {}
    cross_encoder_scores = {}

    # Preserve the original hybrid retrieval ranking.
    for rank, doc in enumerate(candidate_documents, start=1):

        chunk_id = str(
            doc.metadata.get("chunk_id")
            or doc.metadata.get("document_id")
            or id(doc)
        )

        final_rrf_scores[chunk_id] = (
            final_rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

    # Add the CrossEncoder ranking.
    for rank, (doc, score) in enumerate(
        reranked_results,
        start=1
    ):

        chunk_id = str(
            doc.metadata.get("chunk_id")
            or doc.metadata.get("document_id")
            or id(doc)
        )

        final_rrf_scores[chunk_id] = (
            final_rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

        cross_encoder_scores[chunk_id] = float(score)

    # Sort using the combined ranking.
    final_ranked_results = sorted(
        candidate_documents,
        key=lambda doc: final_rrf_scores[
            str(
                doc.metadata.get("chunk_id")
                or doc.metadata.get("document_id")
                or id(doc)
            )
        ],
        reverse=True
    )

    top_documents = final_ranked_results[:k]

    # Keep the same two-item return format for evaluation.
    top_results = [
        (
            doc,
            final_rrf_scores[
                str(
                    doc.metadata.get("chunk_id")
                    or doc.metadata.get("document_id")
                    or id(doc)
                )
            ]
        )
        for doc in top_documents
    ]

    final_results = [
        doc for doc, score in top_results
    ]

    # -------------------------------------------------
    # G. RETRIEVAL DEBUG INFORMATION
    # -------------------------------------------------

    print("\n========== MULTI-DOCUMENT RAG ==========")

    print("Eligible chunks:", len(eligible_chunks))
    print("ChromaDB results:", len(vector_results))
    print("BM25 results:", len(bm25_results))
    print("RRF candidates:", len(candidate_documents))

    print("\nFINAL COMBINED RANKING:")

    for doc, combined_score in top_results:

        chunk_id = str(
            doc.metadata.get("chunk_id")
            or doc.metadata.get("document_id")
            or id(doc)
        )

        print(
            "Source:", doc.metadata.get("source"),
            "| Page:", doc.metadata.get("page"),
            "| Chunk:", chunk_id,
            "| Combined:", round(float(combined_score), 6),
            "| CrossEncoder:", round(
                cross_encoder_scores[chunk_id], 4
            )
        )

    print("========================================\n")

    # -------------------------------------------------
    # H. RETURN RESULTS
    # -------------------------------------------------

    if return_scores:
        return top_results

    return final_results


# =====================================================
# 8. PROCESS MULTIPLE PDF DOCUMENTS
# =====================================================

def create_multi_pdf_agent(uploaded_files):
    """
    Process multiple PDFs and create the RAG agent.

    PDF
    -> Text extraction
    -> Chunking
    -> Gemini embeddings
    -> ChromaDB
    -> BM25
    -> RRF
    -> CrossEncoder
    -> Gemini agent
    """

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

            # Save PDF temporarily

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(pdf_bytes)
                pdf_path = temp_file.name

            # Extract PDF pages

            loader = PyPDFLoader(pdf_path)

            pages = loader.load()

            if not pages:
                raise ValueError(
                    f"No readable pages in {uploaded_file.name}."
                )

            # Split into chunks

            chunks = splitter.split_documents(pages)

            if not chunks:
                raise ValueError(
                    f"No text extracted from {uploaded_file.name}."
                )

            # Add metadata

            for index, chunk in enumerate(chunks):

                chunk_id = f"{document_id}_{index}"

                chunk.metadata["document_id"] = document_id
                chunk.metadata["source"] = uploaded_file.name
                chunk.metadata["chunk_id"] = chunk_id

                page = chunk.metadata.get("page")

                if isinstance(page, int):
                    chunk.metadata["page"] = page + 1

            # Check existing ChromaDB IDs

            existing_data = vector_store.get()

            existing_ids = set(
                existing_data.get("ids", [])
            )

            new_documents = []
            new_ids = []

            for chunk in chunks:

                chunk_id = chunk.metadata["chunk_id"]

                if chunk_id not in existing_ids:

                    new_documents.append(chunk)
                    new_ids.append(chunk_id)

            # Add only new chunks

            if new_documents:

                vector_store.add_documents(
                    documents=new_documents,
                    ids=new_ids
                )

                new_chunks_added += len(new_documents)

            print(
                f"Processed {uploaded_file.name}: "
                f"{len(chunks)} chunks, "
                f"{len(new_documents)} new chunks."
            )

        finally:

            if pdf_path and os.path.exists(pdf_path):
                os.remove(pdf_path)

    # -------------------------------------------------
    # B. LOAD COMPLETE KNOWLEDGE BASE
    # -------------------------------------------------

    all_chunks = load_all_chunks(vector_store)

    if not all_chunks:
        raise ValueError(
            "No documents are available in the knowledge base."
        )

    # -------------------------------------------------
    # C. BUILD BM25 INDEX
    # -------------------------------------------------

    bm25 = build_bm25_index(all_chunks)

    # -------------------------------------------------
    # D. LOAD RERANKER
    # -------------------------------------------------

    reranker = get_reranker()

    # -------------------------------------------------
    # E. CREATE DOCUMENT SEARCH TOOL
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
            source_filter=source_name.strip() or None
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
    # G. RETURN INDEX INFORMATION
    # -------------------------------------------------

    indexed_document_names = sorted({
        doc.metadata.get("source", "Unknown")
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
# 9. CHAT WITH MULTI-DOCUMENT AGENT
# =====================================================

def chat_with_pdf(agent, question: str):
    """
    Send a question to the Gemini agent and
    return its final response.
    """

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
