
import os
import tempfile

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


load_dotenv()


def create_pdf_agent(uploaded_file):
    """
    Load PDF, create embeddings, store vectors,
    and initialize the document question-answering agent.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing in .env")

    # 1. Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        pdf_path = temp_file.name

    try:

        # 2. Load PDF
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        if not pages:
            raise ValueError("The uploaded PDF contains no readable pages.")

        # 3. Split document into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("No text could be extracted from this PDF.")

        # 4. Create embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=api_key
        )

        # 5. Create vector store
        vector_store = InMemoryVectorStore(embeddings)

        vector_store.add_documents(chunks)

        # 6. Define document search tool
        @tool
        def search_document(question: str) -> str:
            """Search the uploaded PDF for relevant information."""

            results = vector_store.similarity_search(
                question,
                k=4
            )

            if not results:
                return "No relevant information found in the document."

            context = []

            for doc in results:

                page = doc.metadata.get("page", "Unknown")

                if isinstance(page, int):
                    page = page + 1

                context.append(
                    f"Page {page}:\n{doc.page_content}"
                )

            return "\n\n".join(context)

        # 7. Create AI agent
        agent = create_agent(
            model="google_genai:gemini-3.5-flash-lite",
            tools=[search_document],
            system_prompt="""
            You are a Document Question Answering AI Agent.

            Answer questions using the uploaded document.

            For document-related questions, use the
            search_document tool.

            Base your answer on retrieved document content.

            If the answer is not present in the document,
            clearly say that you could not find it.

            Mention page numbers when available.

            Do not invent information.
            """
        )

        return agent, len(chunks)

    finally:
        # Remove temporary PDF after loading its content
        if os.path.exists(pdf_path):
            os.remove(pdf_path)



def chat_with_pdf(agent, question):
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    messages = result.get("messages", [])

    if messages:
        last_message = messages[-1]
        content = last_message.content

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts = []

            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

            return "\n".join(text_parts)

    return "I couldn't generate a response."
