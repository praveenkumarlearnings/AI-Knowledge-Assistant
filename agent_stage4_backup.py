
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
    return re.findall(r"\w+", text.lower())


# =====================================================
# 4. INITIALIZE SHARED CHROMADB
# =====================================================

def get_vector_store(api_key: str):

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
# 5. LOAD ALL INDEXED DOCUMENTS
# =====================================================

def load_all_chunks(vector_store):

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
# 7. HYBRID SEARCH + RRF + RERANKING
# =====================================================

def hybrid_search(
    question: str,
    vector_store,
    bm25,
    chunks,
    k=FINAL_TOP_K,
    candidate_k=RERANK_CANDIDATE_K,
    reranker=None,
    source_filter=None
):

    if not chunks:
        return []

    # -------------------------------------------------
    # A. OPTIONAL METADATA FILTER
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

        chunk_id = str(doc.metadata["chunk_id"])

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

    # BM25 rankings
    for rank, doc in enumerate(bm25_results, start=1):

        chunk_id = str(doc.metadata["chunk_id"])

        score = 1 / (rrf_constant + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

        retrieved_documents[chunk_id] = doc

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

    final_results = [
        doc
        for doc, score in reranked_results[:k]
    ]

    # -------------------------------------------------
    # F. DEBUG INFORMATION
    # -------------------------------------------------

    print("\n========== MULTI-DOCUMENT RAG ==========")

    print("Eligible chunks:", len(eligible_chunks))
    print("ChromaDB results:", len(vector_results))
    print("BM25 results:", len(bm25_results))
    print("RRF candidates:", len(candidate_documents))

    print("\nFINAL RERANKED RESULTS:")

    for doc, score in reranked_results[:k]:

        print(
            "Source:", doc.metadata.get("source"),
            "| Page:", doc.metadata.get("page"),
            "| Chunk:", doc.metadata.get("chunk_id"),
            "| Score:", round(float(score), 4)
        )

    print("========================================\n")

    return final_results


# =====================================================
# 8. PROCESS MULTIPLE PDF DOCUMENTS
# =====================================================

def create_multi_pdf_agent(uploaded_files):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing in your .env file."
        )

    if not uploaded_files:
        raise ValueError("Please upload at least one PDF.")

    vector_store = get_vector_store(api_key)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    new_chunks_added = 0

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

            # Extract pages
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

            # Add unique metadata
            for index, chunk in enumerate(chunks):

                chunk_id = f"{document_id}_{index}"

                chunk.metadata["document_id"] = document_id
                chunk.metadata["source"] = uploaded_file.name
                chunk.metadata["chunk_id"] = chunk_id

                page = chunk.metadata.get("page")

                if isinstance(page, int):
                    chunk.metadata["page"] = page + 1

            # Check existing ChromaDB IDs
            chunk_ids = [
                chunk.metadata["chunk_id"]
                for chunk in chunks
            ]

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
    # B. LOAD THE COMPLETE SHARED KNOWLEDGE BASE
    # -------------------------------------------------

    all_chunks = load_all_chunks(vector_store)

    if not all_chunks:
        raise ValueError(
            "No documents are available in the knowledge base."
        )

    # -------------------------------------------------
    # C. BUILD BM25 ACROSS ALL INDEXED DOCUMENTS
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
                "Check the question or the requested source filename."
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
    # G. RETURN AGENT AND INDEX INFORMATION
    # -------------------------------------------------

    indexed_document_names = sorted({
        doc.metadata.get("source", "Unknown")
        for doc in all_chunks
    })

    return (
        agent,
        len(all_chunks),
        indexed_document_names
    )


# =====================================================
# 9. CHAT WITH MULTI-DOCUMENT AGENT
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
