"""Streamlit application for the Invest Telangana Global Summit 2026 Hybrid RAG Assistant."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import streamlit as st

from src.config import AppConfig
from src.exceptions import (
    ConfigurationError,
    GenerationError,
    IngestionError,
    RAGAppError,
    RetrievalError,
    SecurityValidationError,
)
from src.ingestion import ingest_pdf, save_uploaded_pdf
from src.rag_chain import answer_question, build_llm, build_rag_chain
from src.retrieval import (
    build_hybrid_retriever,
    build_or_load_faiss_store,
    normalize_weights,
    retrieve_documents,
)
from src.security import sanitize_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _init_session_state() -> None:
    defaults = {
        "messages": [],
        "chunks": None,
        "vector_store": None,
        "active_pdf": None,
        "chunk_params": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_sources(sources: list) -> None:
    if not sources:
        return
    with st.expander(f"View retrieved sources ({len(sources)} chunks)", expanded=False):
        for idx, doc in enumerate(sources, start=1):
            page = doc.metadata.get("page_display", doc.metadata.get("page", "?"))
            chunk_id = doc.metadata.get("chunk_id", idx - 1)
            source_name = doc.metadata.get("source", "report.pdf")
            st.markdown(
                f"**Source {idx}** — `{source_name}` | **Page {page}** | Chunk `{chunk_id}`"
            )
            st.caption(doc.page_content.strip())
            if idx < len(sources):
                st.divider()


def _resolve_active_pdf(base_config: AppConfig, uploaded_file) -> Path | None:
    if uploaded_file is not None:
        return save_uploaded_pdf(
            file_bytes=uploaded_file.getvalue(),
            filename=uploaded_file.name,
            config=base_config,
        )
    if base_config.default_pdf_path.exists():
        return base_config.default_pdf_path
    return None


def main() -> None:
    st.set_page_config(
        page_title="Invest Telangana 2026 — Hybrid RAG Assistant",
        page_icon="📊",
        layout="wide",
    )
    _init_session_state()

    base_config = AppConfig()

    st.title("Invest Telangana Global Summit 2026")
    st.caption(
        "Hybrid RAG Assistant combining Fixed-Size Chunking, Dense Vector Search (FAISS), "
        "Sparse Lexical Search (BM25), and Reciprocal Rank Fusion via LangChain."
    )

    with st.sidebar:
        st.header("Pipeline Settings")

        api_key_input = st.text_input(
            "OpenAI API Key (optional for retrieval-only)",
            type="password",
            value=base_config.openai_api_key or "",
            help="Stored in memory for this session only. Never logged or persisted.",
        )

        embedding_provider = st.selectbox(
            "Embedding Provider",
            options=["huggingface", "openai"],
            index=0 if base_config.embedding_provider == "huggingface" else 1,
            help="HuggingFace runs locally for free using sentence-transformers/all-MiniLM-L6-v2.",
        )

        st.subheader("1. Fixed-Size Chunking")
        chunk_size = st.slider("Chunk Size (chars)", 200, 2000, base_config.chunk_size, 50)
        max_overlap = max(0, chunk_size - 50)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            0,
            min(500, max_overlap),
            min(base_config.chunk_overlap, max_overlap),
            20,
        )

        st.subheader("2. Hybrid Retrieval")
        top_k = st.slider("Top-K Results", 1, 10, base_config.top_k)
        dense_raw = st.slider("Dense (FAISS) Weight", 0.0, 1.0, base_config.dense_weight, 0.05)
        bm25_raw = st.slider("Sparse (BM25) Weight", 0.0, 1.0, base_config.bm25_weight, 0.05)
        norm_dense, norm_bm25 = normalize_weights(dense_raw, bm25_raw)
        st.caption(f"Normalized weights — FAISS: **{norm_dense:.2f}** | BM25: **{norm_bm25:.2f}**")

        st.subheader("3. Document Source")
        uploaded_file = st.file_uploader(
            "Upload Report PDF",
            type=["pdf"],
            help=f"Max size: {base_config.max_upload_size_mb} MB. Or place '{base_config.default_pdf_name}' in ./data/.",
        )
        if base_config.default_pdf_path.exists():
            st.success(f"Default PDF found: `{base_config.default_pdf_name}`")
        else:
            st.info(
                f"No default PDF in `data/`. Upload a PDF above or copy "
                f"`{base_config.default_pdf_name}` into `./data/`."
            )

        retrieval_only = st.toggle(
            "Retrieval-only mode (no LLM required)",
            value=not bool(api_key_input.strip()),
            help="Show fused hybrid search excerpts directly without calling an LLM.",
        )

        build_clicked = st.button("Build / Refresh Index", type="primary", use_container_width=True)
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    runtime_config = replace(
        base_config,
        openai_api_key=api_key_input.strip() or None,
        embedding_provider=embedding_provider,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        dense_weight=norm_dense,
        bm25_weight=norm_bm25,
    )

    active_pdf_name = (
        uploaded_file.name
        if uploaded_file is not None
        else base_config.default_pdf_name
    )
    current_params = (
        embedding_provider,
        chunk_size,
        chunk_overlap,
        active_pdf_name,
    )
    needs_rebuild = (
        build_clicked
        or (
            st.session_state["vector_store"] is not None
            and st.session_state["chunk_params"] != current_params
        )
    )

    if needs_rebuild:
        try:
            pdf_path = _resolve_active_pdf(runtime_config, uploaded_file)
            if pdf_path is None:
                st.warning(
                    "Please upload the Invest Telangana Global Summit 2026 Report PDF first."
                )
            else:
                with st.spinner("Ingesting PDF, creating fixed-size chunks, and building hybrid index..."):
                    chunks = ingest_pdf(pdf_path, runtime_config)
                    vector_store = build_or_load_faiss_store(
                        chunks=chunks,
                        pdf_path=pdf_path,
                        config=runtime_config,
                    )
                st.session_state["chunks"] = chunks
                st.session_state["vector_store"] = vector_store
                st.session_state["active_pdf"] = pdf_path.name
                st.session_state["chunk_params"] = current_params
                st.success(
                    f"Indexed `{pdf_path.name}` into **{len(chunks)}** fixed-size chunks."
                )
        except (SecurityValidationError, IngestionError, ConfigurationError, RetrievalError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected error during index build")
            st.error("An unexpected error occurred while building the index. Check server logs.")

    # Auto-status banner
    if st.session_state["vector_store"] is not None:
        st.caption(
            f"Active Document: **{st.session_state['active_pdf']}** · "
            f"Chunks: **{len(st.session_state['chunks'])}** · "
            f"Chunking: **{chunk_size}/{chunk_overlap}**"
        )

    # Render chat history
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                _render_sources(message["sources"])

    # Chat input
    user_query = st.chat_input(
        "Ask about investments, sectors, policies, or Bharat Future City..."
    )
    if user_query:
        if st.session_state["vector_store"] is None or st.session_state["chunks"] is None:
            st.warning(
                "Please upload a PDF and click **Build / Refresh Index** in the sidebar first."
            )
            return

        try:
            clean_query = sanitize_query(user_query, max_chars=runtime_config.max_query_chars)
        except SecurityValidationError as exc:
            st.error(str(exc))
            return

        st.session_state["messages"].append({"role": "user", "content": clean_query})
        with st.chat_message("user"):
            st.markdown(clean_query)

        with st.chat_message("assistant"):
            try:
                retriever = build_hybrid_retriever(
                    chunks=st.session_state["chunks"],
                    vector_store=st.session_state["vector_store"],
                    top_k=runtime_config.top_k,
                    dense_weight=runtime_config.dense_weight,
                    bm25_weight=runtime_config.bm25_weight,
                    rrf_c=runtime_config.rrf_c,
                )

                if retrieval_only:
                    with st.spinner("Running hybrid search (FAISS + BM25)..."):
                        docs = retrieve_documents(retriever, clean_query, top_k=runtime_config.top_k)
                    if not docs:
                        answer_text = "No matching passages were found for your query."
                    else:
                        answer_text = (
                            f"Showing top **{len(docs)}** hybrid-retrieved excerpts "
                            "(retrieval-only mode — add an OpenAI API key and disable "
                            "retrieval-only mode to synthesize an LLM answer)."
                        )
                    sources = docs
                else:
                    with st.spinner("Retrieving context and generating grounded answer..."):
                        llm = build_llm(runtime_config)
                        chain = build_rag_chain(
                            retriever=retriever,
                            llm=llm,
                            top_k=runtime_config.top_k,
                        )
                        result = answer_question(chain, clean_query, runtime_config)
                    answer_text = result["answer"]
                    sources = result["sources"]

                st.markdown(answer_text)
                _render_sources(sources)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": answer_text, "sources": sources}
                )
            except (ConfigurationError, RetrievalError, GenerationError, RAGAppError) as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected error during query handling")
                st.error("An unexpected error occurred while processing your question.")


if __name__ == "__main__":
    main()
