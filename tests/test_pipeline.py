"""Unit tests for security helpers, config parsing, and fixed-size chunking."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

# Ensure project root is importable when running pytest directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.exceptions import (
    ConfigurationError,
    GenerationError,
    IngestionError,
    RetrievalError,
    SecurityValidationError,
)
from src.ingestion import load_pdf_documents, split_documents_fixed_size
from src.retrieval import (
    BM25Retriever,
    FAISSVectorStore,
    _index_subdir,
    build_hybrid_retriever,
    normalize_weights,
)
from src.config import AppConfig
from src.rag_chain import (
    answer_question,
    build_llm,
    build_rag_chain,
    format_docs_with_citations,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from src.security import (
    compute_sha256,
    resolve_safe_path,
    sanitize_filename,
    sanitize_query,
    validate_pdf_bytes,
    verify_index_integrity,
    write_index_manifest,
    validate_pdf_file,
)


def test_sanitize_filename_strips_traversal():
    assert sanitize_filename("../../secret/report.pdf") == "report.pdf"
    assert sanitize_filename("My Report (2026)!.pdf") == "My Report _2026_.pdf"


def test_sanitize_filename_rejects_non_pdf():
    with pytest.raises(SecurityValidationError):
        sanitize_filename("malware.exe")


def test_resolve_safe_path_blocks_escape(tmp_path: Path):
    safe = resolve_safe_path(tmp_path, "report.pdf")
    assert safe.parent == tmp_path.resolve()
    with pytest.raises(SecurityValidationError):
        resolve_safe_path(tmp_path, "../outside.pdf")


def test_validate_pdf_bytes_checks_magic_header():
    with pytest.raises(SecurityValidationError):
        validate_pdf_bytes(b"not a pdf", "fake.pdf", max_bytes=1024)
    assert validate_pdf_bytes(b"%PDF-1.7\ncontent", "valid.pdf", max_bytes=1024) == "valid.pdf"


def test_validate_pdf_bytes_enforces_size_limit():
    with pytest.raises(SecurityValidationError):
        validate_pdf_bytes(b"%PDF-1.7" + b"a" * 100, "big.pdf", max_bytes=50)


def test_sanitize_query_strips_control_chars_and_bounds():
    assert sanitize_query("  What is Bharat\x00 Future City?  ") == "What is Bharat Future City?"
    with pytest.raises(SecurityValidationError):
        sanitize_query("   ")
    with pytest.raises(SecurityValidationError):
        sanitize_query("x" * 200, max_chars=50)


def test_index_integrity_manifest(tmp_path: Path):
    (tmp_path / "index.faiss").write_bytes(b"faiss-bytes")
    (tmp_path / "documents.json").write_text(
        '[{"page_content": "test", "metadata": {}, "id": null}]',
        encoding="utf-8",
    )
    assert verify_index_integrity(tmp_path) is False

    write_index_manifest(tmp_path)
    assert verify_index_integrity(tmp_path) is True
    assert len(compute_sha256(tmp_path / "index.faiss")) == 64

    # Tampering invalidates manifest
    (tmp_path / "documents.json").write_text("tampered", encoding="utf-8")
    assert verify_index_integrity(tmp_path) is False


def test_normalize_weights():
    assert normalize_weights(0.6, 0.4) == (0.6, 0.4)
    assert normalize_weights(3.0, 1.0) == (0.75, 0.25)
    assert normalize_weights(0.0, 0.0) == (0.5, 0.5)


def test_fixed_size_chunking_metadata_and_validation():
    class _FakeDoc:
        def __init__(self, page_content: str, metadata: dict):
            self.page_content = page_content
            self.metadata = metadata

    pytest.importorskip("langchain_text_splitters")
    doc = _FakeDoc("A" * 1000, {"source": "/tmp/report.pdf", "page": 0})
    chunks = split_documents_fixed_size([doc], chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 4
    assert chunks[0].metadata["source"] == "report.pdf"
    assert chunks[0].metadata["page_display"] == 1
    assert chunks[0].metadata["chunk_id"] == 0
    assert len(chunks[0].page_content) == 300

    with pytest.raises(IngestionError):
        split_documents_fixed_size([], chunk_size=300, chunk_overlap=50)
    with pytest.raises(IngestionError):
        split_documents_fixed_size([doc], chunk_size=300, chunk_overlap=300)


def test_bm25_retriever_returns_relevant_document():
    documents = [
        Document(page_content="Telangana attracts investment", metadata={"chunk_id": 0}),
        Document(page_content="Bharat Future City policy", metadata={"chunk_id": 1}),
    ]
    retriever = BM25Retriever.from_documents(documents, k=1)

    result = retriever.invoke("investment")

    assert len(result) == 1
    assert result[0].metadata["chunk_id"] == 0


def test_pickle_free_faiss_store_round_trip(tmp_path: Path):
    class _FakeEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(text)), 1.0] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return [float(len(text)), 1.0]

    store = FAISSVectorStore.from_documents(
        [
            Document(page_content="small", metadata={"page": 1}),
            Document(page_content="much longer text", metadata={"page": 2}),
        ],
        _FakeEmbeddings(),
    )
    store.save_local(str(tmp_path))

    loaded = FAISSVectorStore.load_local(str(tmp_path), _FakeEmbeddings())
    results = loaded.similarity_search("small", k=1)

    assert len(results) == 1
    assert results[0].page_content == "small"


def test_pdf_file_validation_rejects_missing_empty_and_wrong_type(tmp_path: Path):
    missing = tmp_path / "missing.pdf"
    with pytest.raises(SecurityValidationError):
        validate_pdf_file(missing, max_bytes=1024)

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(SecurityValidationError):
        validate_pdf_file(empty, max_bytes=1024)

    wrong_type = tmp_path / "wrong.txt"
    wrong_type.write_text("%PDF-", encoding="utf-8")
    with pytest.raises(SecurityValidationError):
        validate_pdf_file(wrong_type, max_bytes=1024)

    oversized = tmp_path / "large.pdf"
    oversized.write_bytes(b"%PDF-" + b"a" * 100)
    with pytest.raises(SecurityValidationError):
        validate_pdf_file(oversized, max_bytes=50)


def test_load_pdf_documents_returns_encrypted_and_invalid_errors(tmp_path: Path):
    invalid = tmp_path / "invalid.pdf"
    invalid.write_bytes(b"%PDF-invalid")
    with pytest.raises(IngestionError):
        load_pdf_documents(invalid, AppConfig())

    missing = tmp_path / "missing.pdf"
    with pytest.raises(SecurityValidationError):
        load_pdf_documents(missing, AppConfig())


def test_hybrid_retriever_validation_rejects_invalid_configuration():
    documents = [Document(page_content="Telangana investment")]

    class _FakeEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            del text
            return [1.0, 0.0]

    store = FAISSVectorStore.from_documents(documents, _FakeEmbeddings())

    with pytest.raises(RetrievalError):
        build_hybrid_retriever(documents, store, top_k=0)
    with pytest.raises(RetrievalError):
        build_hybrid_retriever(documents, store, dense_weight=float("nan"))
    with pytest.raises(RetrievalError):
        build_hybrid_retriever(documents, store, dense_weight=0.0, bm25_weight=0.0)
    with pytest.raises(RetrievalError):
        build_hybrid_retriever(documents, store, rrf_c=0)


def test_citation_formatter_handles_missing_and_present_metadata():
    assert format_docs_with_citations([]) == "No relevant context chunks were retrieved."

    doc = Document(
        page_content="  Investment figure  ",
        metadata={
            "source": "report.pdf",
            "page_display": 7,
            "chunk_id": 12,
        },
    )
    formatted = format_docs_with_citations([doc])
    assert "[Excerpt 1 | report.pdf | Page 7 | Chunk 12]" in formatted
    assert "Investment figure" in formatted


def test_embedding_cache_identity_changes_with_model(tmp_path: Path):
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-test")
    base = replace(
        AppConfig(),
        index_dir=tmp_path / "vectorstore",
        hf_embedding_model="model-a",
    )
    model_a = _index_subdir(base, pdf_path, 800, 120)

    changed = replace(base, hf_embedding_model="model-b")
    model_b = _index_subdir(changed, pdf_path, 800, 120)

    assert model_a != model_b
    assert model_a.name.startswith("huggingface_")
    assert model_b.name.startswith("huggingface_")


def test_build_llm_requires_api_key():
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        build_llm(replace(AppConfig(), openai_api_key=None))


def test_rag_chain_rejects_invalid_top_k():
    with pytest.raises(RetrievalError, match="top_k"):
        build_rag_chain(None, None, top_k=0)


def test_answer_question_rejects_empty_model_answer():
    class _EmptyChain:
        def invoke(self, query: str):
            del query
            return {"answer": "  ", "documents": []}

    with pytest.raises(GenerationError, match="empty answer"):
        answer_question(_EmptyChain(), "What is the investment figure?", AppConfig())
