AI Knowledge Assistant – Multi-Document RAG System

An AI-powered document question-answering application that allows users to upload multiple PDF documents and ask questions using natural language. Built with Python, Streamlit and Google Gemini, the system uses Retrieval-Augmented Generation (RAG) to generate answers grounded in uploaded documents.

## Project Overview

Traditional LLM chatbots may generate answers that are not supported by a user's documents. This project addresses that challenge by combining document retrieval, semantic search, keyword search and reranking to provide relevant context before generating an answer.

The application also includes document-level retrieval filtering to help prevent information from previously indexed PDFs from appearing in answers about the current uploads.

Key Features

- **Multi-PDF Upload:** Upload and query multiple PDF documents.
- **Document Processing:** Extract text, split content into chunks and maintain document metadata.
- **Semantic Search:** Generate embeddings using Google Gemini.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Hybrid Retrieval:** Combine semantic search with BM25 keyword retrieval.
- **Reciprocal Rank Fusion (RRF):** Combine rankings from different retrieval methods.
- **Cross-Encoder Reranking:** Reorder retrieved candidates based on query relevance.
- **Document Isolation:** Filter retrieval results using document identifiers.
- **Answer Evaluation:** Evaluate answer quality and grounding.
- **Refusal Evaluation:** Test how the application handles questions that cannot be answered from the available documents.

System Architecture

```text
         PDF Upload
              |
              v
       Text Extraction
              |
              v
       Text Chunking
              |
              v
      Gemini Embeddings
              |
              v
         ChromaDB
              |
              v
       User Question
              |
        +-----+-----+
        |           |
        v           v
   Semantic      BM25
    Search       Search
        |           |
        +-----+-----+
              |
              v
       Reciprocal Rank
          Fusion
              |
              v
      Cross-Encoder
        Reranking
              |
              v
       Relevant Context
              |
              v
       Gemini LLM
              |
              v
       Grounded Answer
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Application Architecture | Retrieval-Augmented Generation |

## Project Structure

```text
AI-Knowledge-Assistant/
│
├── app.py
├── agent.py
├── main.py
├── evaluation_dataset.py
├── answer_evaluation_dataset.py
├── evaluate_rag.py
├── evaluate_answers.py
├── evaluate_refusals.py
├── test_context.py
├── test_reranker.py
├── unanswerable_questions.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/praveenkumarlearnings/AI-Knowledge-Assistant.git
cd AI-Knowledge-Assistant
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment (Windows PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Configure your Gemini API key**

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit `.env` to GitHub.

**6. Run the application**

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## Evaluation and Testing

The project includes separate evaluation scripts to investigate different parts of the RAG pipeline:

- Retrieval evaluation – assess document retrieval performance.
- Answer evaluation – assess generated answers against expected results.
- Refusal evaluation – test responses to unsupported questions.
- Context testing – inspect retrieved context.
- Reranker testing – examine Cross-Encoder ranking behavior.

Evaluation reports are generated in CSV format for further analysis.

Engineering Challenges

Some of the important challenges explored during development:

1. Improving retrieval relevance by combining semantic and keyword search.
2. Combining retrieval rankings using Reciprocal Rank Fusion.
3. Improving candidate ordering with Cross-Encoder reranking.
4. Preventing previously indexed documents from contaminating current document retrieval.
5. Evaluating unsupported questions to identify potential hallucinations.

Future Improvements

- Deploy the application with a public Streamlit demo.
- Add authentication and secure multi-user session isolation.
- Improve retrieval and answer evaluation with larger test datasets.
- Add monitoring, logging and performance measurements.
- Improve scalability and production deployment architecture.

Project Status

Portfolio Project – In Development

This project demonstrates hands-on engineering with RAG architecture, hybrid information retrieval, vector databases, LLM integration and evaluation workflows. Production deployment, multi-user security and scalability improvements remain future work.

Author

PRAVEENKUMAR S

GitHub: [@praveenkumarlearnings](https://github.com/praveenkumarlearnings)

Repository: [AI Knowledge Assistant](https://github.com/praveenkumarlearnings/AI-Knowledge-Assistant)
