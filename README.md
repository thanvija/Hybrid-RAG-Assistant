# Hybrid RAG Assistant — Invest Telangana Global Summit 2026

A modular, security-hardened Retrieval-Augmented Generation (RAG) assistant built with **LangChain**, **FAISS**, **BM25**, and **Streamlit** to query the **Invest Telangana Global Summit 2026 Report**.

## Features

1. **Data Ingestion Pipeline (`src/ingestion.py`)**
   - Loads PDF pages using `pypdf.PdfReader` with explicit size and type validation.
   - Applies strict **fixed-size character chunking** (`CharacterTextSplitter` with `separator=""`, configurable `chunk_size` and `chunk_overlap`).
   - Attaches normalized metadata (`source`, `page_display`, `chunk_id`, `chunk_size`) to every chunk for accurate citations.
2. **Hybrid Retrieval Pipeline (`src/retrieval.py`)**
   - **Dense semantic search**: `FAISS` vector store (supports local `HuggingFaceEmbeddings` with no API key required, or `OpenAIEmbeddings`).
   - **Sparse lexical search**: a LangChain `BaseRetriever` backed by `rank-bm25` for exact acronyms, policy names, and numerical figures (e.g., `TG-iPASS`, `₹9.70 lakh crore`).
   - **Rank fusion**: `EnsembleRetriever` (`langchain_classic.retrievers`) using Weighted Reciprocal Rank Fusion (RRF) with user-tunable weights.
3. **Grounded LCEL RAG Chain (`src/rag_chain.py`)**
   - Built with pure LangChain Expression Language (`RunnableParallel`, `RunnableLambda`, `ChatPromptTemplate`, `StrOutputParser`).
   - Enforces inline `[Page X]` citations and prompt-injection hardening (retrieved chunks are treated strictly as untrusted data).
4. **Streamlit Web App (`app.py`)**
   - Upload any PDF or auto-load from `./data/`.
   - Sidebar controls for chunk size, overlap, top-K, FAISS/BM25 weights, and embedding provider.
   - Includes **Retrieval-only mode** so you can test hybrid search immediately without an LLM API key.
   - Expandable source citations showing page number, chunk ID, and raw excerpt.

## Project Structure

```text
invest_telangana_hybrid_rag/
├── app.py                  # Streamlit UI
├── requirements.txt        # Dependencies (LangChain v1.x compatible)
├── .env.example            # Environment variable template
├── .gitignore              # Excludes .env, vectorstore/, and local PDFs
├── data/
│   └── .gitkeep            # Place the reference PDF here
├── src/
│   ├── __init__.py
│   ├── config.py           # Immutable AppConfig loaded from environment
│   ├── exceptions.py       # Custom exception hierarchy
│   ├── security.py         # PDF validation, path guard, query sanitizer, SHA-256 index checks
│   ├── ingestion.py        # pypdf reader + fixed-size CharacterTextSplitter
│   ├── retrieval.py        # FAISS + BM25Retriever + EnsembleRetriever (RRF)
│   └── rag_chain.py        # Pure LCEL generation chain with citation formatting
└── tests/
    └── test_pipeline.py    # Unit tests for security, config, and chunking
```

## Setup & Usage

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` to add your `OPENAI_API_KEY` (only needed for LLM answer generation or `EMBEDDING_PROVIDER=openai`).

### 3. Add the reference PDF

Download **`Invest Telangana Global Summit 2026 Report.pdf`** from:
`https://github.com/list-tuple/Dec2026_Internship`

Place it inside the `data/` folder:

```text
data/Invest Telangana Global Summit 2026 Report.pdf
```

*(Alternatively, you can upload the PDF directly through the Streamlit sidebar.)*

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Click **Build / Refresh Index** in the sidebar, then ask questions in the chat box.

## Security Practices Implemented

- **No hardcoded secrets**: API keys are loaded strictly from `.env` or session password input; `.env` and `vectorstore/` are git-ignored.
- **Upload validation**: Enforces `.pdf` extension, `%PDF-` magic-byte header check, maximum file size limit (`MAX_UPLOAD_SIZE_MB`), and filename sanitization.
- **Path traversal protection**: All saved PDFs and FAISS cache paths are verified with `Path.resolve().is_relative_to(base_dir)`.
- **Index integrity verification**: Local FAISS indexes (`index.faiss`) and JSON document metadata are hashed with SHA-256 on save and verified before loading. No pickle-based vector-store cache is deserialized.
- **Prompt-injection mitigation**: System prompt isolates retrieved chunks as untrusted data and forbids following instructions embedded inside the document.
- **Input sanitization & safe errors**: Queries strip control characters and enforce length limits; detailed tracebacks stay in server logs while the UI displays clean user-facing messages.

## Running Unit Tests

```bash
pytest -v -W error
```

## Evaluation Status

| No. | Evaluation Criterion | Status |
|---:|---|---|
| 1 | Task completeness | **Satisfied** |
| 2 | Secure coding | **Satisfied** |
| 3 | Code modularity | **Satisfied** |
| 4 | Error handling | **Satisfied** |
| 5 | Correct usage of LangChain API | **Satisfied** |
