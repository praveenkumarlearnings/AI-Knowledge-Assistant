
import streamlit as st

from main import chat_with_gemini
from agent import create_pdf_agent, chat_with_pdf


# ---------------------------------
# 1. Page configuration
# ---------------------------------

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Knowledge Assistant")

st.caption(
    "General Gemini Chatbot + PDF RAG AI Agent"
)


# ---------------------------------
# 2. Initialize session state
# ---------------------------------

if "general_messages" not in st.session_state:
    st.session_state.general_messages = []

if "pdf_messages" not in st.session_state:
    st.session_state.pdf_messages = []

if "pdf_agent" not in st.session_state:
    st.session_state.pdf_agent = None

if "pdf_file_name" not in st.session_state:
    st.session_state.pdf_file_name = None


# ---------------------------------
# 3. Sidebar
# ---------------------------------

st.sidebar.title("Chatbot Settings")

mode = st.sidebar.selectbox(
    "Choose Chatbot",
    [
        "General Gemini Chat",
        "PDF RAG Agent"
    ]
)

if st.sidebar.button("Clear Current Chat"):

    if mode == "General Gemini Chat":
        st.session_state.general_messages = []

    else:
        st.session_state.pdf_messages = []

    st.rerun()


# ---------------------------------
# 4. General Chat UI
# ---------------------------------

if mode == "General Gemini Chat":

    st.subheader("💬 General AI Chat")

    st.info("Ask anything. Gemini will generate an answer.")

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


# ---------------------------------
# 5. PDF RAG Chat UI
# ---------------------------------

else:

    st.subheader("📄 PDF Document Chat")

    st.write(
        "Upload a PDF document and ask questions about its content."
    )

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if uploaded_file:

        # Reset old agent when a different file is selected
        if (
            st.session_state.pdf_file_name
            != uploaded_file.name
        ):

            st.session_state.pdf_agent = None
            st.session_state.pdf_file_name = uploaded_file.name
            st.session_state.pdf_messages = []

        if st.button("Process PDF", type="primary"):

            try:

                with st.spinner(
                    "Extracting text, creating embeddings and indexing PDF..."
                ):

                    agent, chunk_count = create_pdf_agent(
                        uploaded_file
                    )

                    st.session_state.pdf_agent = agent

                st.success(
                    f"PDF indexed successfully! "
                    f"{chunk_count} chunks created."
                )

            except Exception as e:

                st.error(f"PDF Processing Error: {e}")

    # Display PDF chat history
    for message in st.session_state.pdf_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # PDF question input
    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        if st.session_state.pdf_agent is None:

            st.warning(
                "Please upload and process a PDF first."
            )

        else:

            st.session_state.pdf_messages.append({
                "role": "user",
                "content": question
            })

            try:

                with st.spinner(
                    "Searching document and generating answer..."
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

                st.error(f"PDF Agent Error: {e}")

            st.rerun()
