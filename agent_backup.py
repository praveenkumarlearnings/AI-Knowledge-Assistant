
import os
import re
import hashlib
import tempfile

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool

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

CHROMA_DIR = "chroma_db"

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Number of final chunks sent to Gemini
FINAL_TOP_K = 4

# Number of candidates passed to the reranker
RERANK_CANDIDATE_K = 12

# Number of results retrieved from each search method
RETRIEVAL_TOP_K = 8

# Cache the reranker so it is loaded only once
_reranker = None


# =====================================================
# 2. LOAD CROSS-ENCODER RERANKER
# =====================================================

def get_reranker():
    """
    Load the Cross-Encoder model once and reuse it.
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
    Convert text into lowercase tokens for BM25.
    """

    return re.findall(r"\w+", text.lower())


# =====================================================
# 4. HYBRID SEARCH + RRF + RERANKING
# =====================================================

def hybrid_search(
    question: str,
    vector_store,
    bm25,
    chunks,
    k: int = FINAL_TOP_K,
    candidate_k: int = RERANK_CANDIDATE_K,
    reranker=None
):
    """
    Complete retrieval pipeline:

    1. ChromaDB semantic search
    2. BM25 keyword search
    3. Reciprocal Rank Fusion
    4. Cross-Encoder reranking

    Returns the highest-ranked document chunks.
    """

    if not chunks:
        return []

    # -------------------------------------------------
    # A. SEMANTIC SEARCH USING CHROMADB
    # -------------------------------------------------

    vector_results = vector_store.similarity_search(
        query=question,
        k=min(RETRIEVAL_TOP_K, len(chunks))
    )

    # -------------------------------------------------
    # B. KEYWORD SEARCH USING BM25
    # -------------------------------------------------

    query_tokens = tokenize_text(question)

    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    # Keep only chunks with a positive keyword score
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
    # C. RECIPROCAL RANK FUSION (RRF)
    # -------------------------------------------------

    rrf_scores = {}
    retrieved_documents = {}

    rrf_constant = 60

    # Add ChromaDB rankings
    for rank, doc in enumerate(vector_results, start=1):

        chunk_id = str(doc.metadata["chunk_id"])

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

    # Add BM25 rankings
    for rank, doc in enumerate(bm25_results, start=1):

        chunk_id = str(doc.metadata["chunk_id"])

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

    # Sort chunks using their combined RRF scores
    ranked_chunk_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # Keep a larger candidate pool for reranking
    candidate_documents = [
        retrieved_documents[chunk_id]
        for chunk_id in ranked_chunk_ids[:candidate_k]
    ]

    if not candidate_documents:
        return []

    # -------------------------------------------------
    # D. CROSS-ENCODER RERANKING
    # -------------------------------------------------

    if reranker is None:
        reranker = get_reranker()

    # Create question-document pairs
    pairs = [
        (question, doc.page_content)
        for doc in candidate_documents
    ]

    # Calculate relevance scores
    relevance_scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    # Combine documents and scores
    reranked_results = list(
        zip(candidate_documents, relevance_scores)
    )

    # Highest relevance score first
    reranked_results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Select the final best chunks
    final_results = [
        doc
        for doc, score in reranked_results[:k]
    ]

    # -------------------------------------------------
    # E. RETRIEVAL DEBUG INFORMATION
    # -------------------------------------------------

    print("\n========== ADVANCED RAG RETRIEVAL ==========")

    print("\nChromaDB results:", len(vector_results))
    print("BM25 results:", len(bm25_results))
    print("RRF candidates:", len(candidate_documents))

    print("\nRERANKED RESULTS:")

    for doc, score in reranked_results[:k]:

        print(
            "Chunk:", doc.metadata.get("chunk_id"),
            "| Page:", doc.metadata.get("page"),
            "| Score:", round(float(score), 4)
        )

    print("============================================\n")

    return final_results


# =====================================================
# 5. CREATE PDF RAG AGENT
# =====================================================

def create_pdf_agent(uploaded_file):
    """
    Process an uploaded PDF.

    Pipeline:

    PDF
    -> Text extraction
    -> Chunking
    -> Gemini embeddings
    -> Persistent ChromaDB
    -> BM25
    -> RRF
    -> Cross-Encoder reranking
    -> Gemini agent
    """

    # -------------------------------------------------
    # A. CHECK GEMINI API KEY
    # -------------------------------------------------

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing in your .env file."
        )

    # -------------------------------------------------
    # B. READ UPLOADED PDF
    # -------------------------------------------------

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")

    # Generate a unique ID based on PDF contents
    document_id = hashlib.sha256(
        pdf_bytes
    ).hexdigest()[:16]

    collection_name = f"pdf_{document_id}"

    persist_path = os.path.join(
        CHROMA_DIR,
        document_id
    )

    pdf_path = None

    try:

        # -------------------------------------------------
        # C. SAVE PDF TEMPORARILY
        # -------------------------------------------------

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(pdf_bytes)

            pdf_path = temp_file.name

        # -------------------------------------------------
        # D. EXTRACT PDF PAGES
        # -------------------------------------------------

        loader = PyPDFLoader(pdf_path)

        pages = loader.load()

        if not pages:
            raise ValueError(
                "The uploaded PDF contains no readable pages."
            )

        # -------------------------------------------------
        # E. SPLIT TEXT INTO CHUNKS
        # -------------------------------------------------

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True
        )

        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError(
                "No text could be extracted from this PDF."
            )

        # -------------------------------------------------
        # F. ADD CHUNK METADATA
        # -------------------------------------------------

        for index, chunk in enumerate(chunks):

            chunk.metadata["source"] = uploaded_file.name

            chunk.metadata["chunk_id"] = index

            # Convert zero-based page to human page number
            page = chunk.metadata.get("page")

            if isinstance(page, int):
                chunk.metadata["page"] = page + 1

        # -------------------------------------------------
        # G. INITIALIZE GEMINI EMBEDDINGS
        # -------------------------------------------------

        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=api_key
        )

        # -------------------------------------------------
        # H. INITIALIZE PERSISTENT CHROMADB
        # -------------------------------------------------

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_path
        )

        # -------------------------------------------------
        # I. STORE DOCUMENT CHUNKS
        # -------------------------------------------------

        chunk_ids = [
            f"{document_id}_{index}"
            for index in range(len(chunks))
        ]

        existing_data = vector_store.get()

        existing_ids = set(
            existing_data.get("ids", [])
        )

        new_documents = []
        new_ids = []

        for index, chunk in enumerate(chunks):

            if chunk_ids[index] not in existing_ids:

                new_documents.append(chunk)

                new_ids.append(chunk_ids[index])

        if new_documents:

            vector_store.add_documents(
                documents=new_documents,
                ids=new_ids
            )

        # -------------------------------------------------
        # J. BUILD BM25 INDEX
        # -------------------------------------------------

        tokenized_chunks = [
            tokenize_text(chunk.page_content)
            for chunk in chunks
        ]

        bm25 = BM25Okapi(tokenized_chunks)

        # -------------------------------------------------
        # K. LOAD CROSS-ENCODER
        # -------------------------------------------------

        reranker = get_reranker()

        # -------------------------------------------------
        # L. CREATE DOCUMENT SEARCH TOOL
        # -------------------------------------------------

        @tool
        def search_document(question: str) -> str:
            """
            Search the uploaded PDF using Advanced RAG.

            Combines ChromaDB, BM25, RRF and Cross-Encoder.
            """

            results = hybrid_search(
                question=question,
                vector_store=vector_store,
                bm25=bm25,
                chunks=chunks,
                k=FINAL_TOP_K,
                candidate_k=RERANK_CANDIDATE_K,
                reranker=reranker
            )

            if not results:
                return (
                    "No relevant information was found "
                    "in the uploaded document."
                )

            context = []

            for doc in results:

                page = doc.metadata.get(
                    "page",
                    "Unknown"
                )

                source = doc.metadata.get(
                    "source",
                    uploaded_file.name
                )

                context.append(
                    f"Source: {source}\n"
                    f"Page: {page}\n"
                    f"Content:\n{doc.page_content}"
                )

            return "\n\n".join(context)

        # -------------------------------------------------
        # M. CREATE GEMINI AI AGENT
        # -------------------------------------------------

        agent = create_agent(
            model="google_genai:gemini-3.5-flash-lite",
            tools=[search_document],
            system_prompt="""
            You are an intelligent PDF Question Answering AI Agent.

            Your responsibility is to answer questions using
            the uploaded PDF document.

            INSTRUCTIONS:

            1. For document-related questions, always use
               the search_document tool.

            2. Base your answers on retrieved document content.

            3. Never invent facts or information.

            4. If the answer is not available in the document,
               clearly state that you could not find it.

            5. Mention the source filename and page numbers
               when available.

            6. If multiple document sections are relevant,
               combine their information carefully.

            7. Provide clear, structured and understandable answers.

            8. Distinguish document facts from your own
               explanations when necessary.

            9. Do not claim that a technology or skill is required
               unless the retrieved document supports that claim.
            """
        )

        # Return agent and total chunk count
        return agent, len(chunks)

    finally:

        # -------------------------------------------------
        # N. DELETE TEMPORARY PDF
        # -------------------------------------------------

        if pdf_path and os.path.exists(pdf_path):
            os.remove(pdf_path)


# =====================================================
# 6. CHAT WITH PDF AGENT
# =====================================================

def chat_with_pdf(agent, question: str):
    """
    Send a question to the PDF agent
    and return the final text response.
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

    # Get the final agent message
    content = messages[-1].content

    if isinstance(content, str):
        return content

    # Handle structured response content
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
