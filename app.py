
import hashlib
import streamlit as st

from main import chat_with_gemini
from agent import create_multi_pdf_agent, chat_with_pdf


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Knowledge Assistant")

st.caption(
    "General Gemini Chat + Multi-Document RAG Agent"
)


# =====================================================
# 2. INITIALIZE SESSION STATE
# =====================================================

defaults = {
    "general_messages": [],
    "pdf_messages": [],
    "pdf_agent": None,
    "pdf_file_signature": None,
    "indexed_document_names": [],
    "indexed_chunk_count": 0
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 3. SIDEBAR
# =====================================================

st.sidebar.title("Chatbot Settings")

mode = st.sidebar.selectbox(
    "Choose Chatbot",
    [
        "General Gemini Chat",
        "Multi-Document RAG Agent"
    ]
)

if st.sidebar.button("Clear Current Chat"):

    if mode == "General Gemini Chat":
        st.session_state.general_messages = []

    else:
        st.session_state.pdf_messages = []

    st.rerun()


# =====================================================
# 4. GENERAL GEMINI CHAT
# =====================================================

if mode == "General Gemini Chat":

    st.subheader("💬 General AI Chat")

    st.info(
        "Ask anything. Gemini will generate an answer."
    )

    messages = st.session_state.general_messages

    for message in messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask Gemini anything..."
    )

    if question:

        history = messages.copy()

        messages.append({
            "role": "user",
            "content": question
        })

        try:

            with st.spinner("Gemini is thinking..."):

                response = chat_with_gemini(
                    question,
                    history
                )

            messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as e:

            messages.pop()

            st.error(f"Gemini Error: {e}")

        st.rerun()


# =====================================================
# 5. MULTI-DOCUMENT RAG AGENT
# =====================================================

else:

    st.subheader("📚 Multi-Document RAG Assistant")

    st.write(
        "Upload multiple PDFs and ask questions "
        "across all indexed documents."
    )

    # -------------------------------------------------
    # A. MULTIPLE PDF UPLOAD
    # -------------------------------------------------

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    # -------------------------------------------------
    # B. DETECT UPLOAD CHANGES
    # -------------------------------------------------

    current_signature = tuple(
        (
            file.name,
            hashlib.sha256(
                file.getvalue()
            ).hexdigest()
        )
        for file in uploaded_files
    )

    if (
        current_signature
        != st.session_state.pdf_file_signature
    ):

        st.session_state.pdf_agent = None
        st.session_state.pdf_messages = []
        st.session_state.pdf_file_signature = current_signature

    # -------------------------------------------------
    # C. DISPLAY SELECTED FILES
    # -------------------------------------------------

    if uploaded_files:

        st.write("### Selected PDF documents")

        for file in uploaded_files:

            st.write(
                f"📄 {file.name} "
                f"({file.size / 1024:.1f} KB)"
            )

        # -------------------------------------------------
        # D. PROCESS ALL UPLOADED FILES
        # -------------------------------------------------

        if st.button(
            "Process All PDFs",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Extracting PDFs, creating embeddings, "
                    "indexing documents and building search..."
                ):

                    (
                        agent,
                        total_chunks,
                        document_names
                    ) = create_multi_pdf_agent(
                        uploaded_files
                    )

                    st.session_state.pdf_agent = agent

                    st.session_state.indexed_chunk_count = total_chunks

                    st.session_state.indexed_document_names = document_names

                st.success(
                    "Knowledge base processed successfully!"
                )

                st.info(
                    f"Total indexed chunks: {total_chunks}"
                )

            except Exception as e:

                st.session_state.pdf_agent = None

                st.error(
                    f"PDF Processing Error: {e}"
                )

    else:

        st.info(
            "Upload one or more PDFs to start."
        )

    # -------------------------------------------------
    # E. DISPLAY INDEXED KNOWLEDGE BASE
    # -------------------------------------------------

    if st.session_state.indexed_document_names:

        with st.expander(
            "View documents in the shared knowledge base"
        ):

            for name in st.session_state.indexed_document_names:
                st.write(f"📄 {name}")

            st.caption(
                f"Total indexed chunks: "
                f"{st.session_state.indexed_chunk_count}"
            )

    # -------------------------------------------------
    # F. DISPLAY CHAT HISTORY
    # -------------------------------------------------

    for message in st.session_state.pdf_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # -------------------------------------------------
    # G. ASK QUESTIONS
    # -------------------------------------------------

    question = st.chat_input(
        "Ask a question across your PDFs..."
    )

    if question:

        if st.session_state.pdf_agent is None:

            st.warning(
                "Please upload and process your PDFs first."
            )

        else:

            st.session_state.pdf_messages.append({
                "role": "user",
                "content": question
            })

            try:

                with st.spinner(
                    "Searching all documents and generating an answer..."
                ):

                    response = chat_with_pdf(
                        st.session_state.pdf_agent,
                        question
                    )

                st.session_state.pdf_messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:

                st.session_state.pdf_messages.pop()

                st.error(
                    f"PDF Agent Error: {e}"
                )

            st.rerun()
