"""Data ingestion pipeline using PyPDFLoader and fixed-size chunking."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

from src.config import AppConfig
from src.exceptions import IngestionError
from src.exceptions import SecurityValidationError
from src.security import (
    resolve_safe_path,
    validate_pdf_bytes,
    validate_pdf_file,
)

logger = logging.getLogger(__name__)


def save_uploaded_pdf(file_bytes: bytes, filename: str, config: AppConfig) -> Path:
    """Validate and safely store an uploaded PDF inside config.data_dir."""
    safe_name = validate_pdf_bytes(file_bytes, filename, config.max_upload_bytes)
    config.data_dir.mkdir(parents=True, exist_ok=True)
    target_path = resolve_safe_path(config.data_dir, safe_name)
    target_path.write_bytes(file_bytes)
    logger.info("Saved validated PDF to %s (%d bytes)", target_path.name, len(file_bytes))
    return target_path


def load_pdf_documents(
    pdf_path: Path,
    config: AppConfig
) -> List[Document]:
    """Load PDF pages using pypdf."""

    try:
        validate_pdf_file(pdf_path, config.max_upload_bytes)
        reader = PdfReader(str(pdf_path))

        if reader.is_encrypted:
            raise IngestionError("Encrypted PDFs are not supported.")

        documents = []

        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                        "page_display": page_number + 1,
                    },
                )
            )

        logger.info(
            "Loaded %d non-empty pages from %s",
            len(documents),
            pdf_path.name,
        )

        return documents

    except (IngestionError, SecurityValidationError):
        raise
    except Exception as exc:
        logger.exception("PDF loading failed")
        raise IngestionError(
            "Could not extract text from the PDF."
        ) from exc


def split_documents_fixed_size(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """Split documents into fixed-size chunks with controlled overlap.

    Uses LangChain's CharacterTextSplitter with separator="" to guarantee
    strict fixed-length character windows (preserving chunk metadata).
    """
    if not documents:
        raise IngestionError("Cannot chunk an empty list of documents.")
    if chunk_size < 100:
        raise IngestionError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise IngestionError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise IngestionError("Chunking produced zero text chunks.")

    for idx, chunk in enumerate(chunks):
        source_name = Path(str(chunk.metadata.get("source", "unknown.pdf"))).name
        page_num = chunk.metadata.get("page", 0)
        chunk.metadata["source"] = source_name
        chunk.metadata["page_display"] = int(page_num) + 1
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    logger.info(
        "Created %d fixed-size chunks (size=%d, overlap=%d)",
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def ingest_pdf(
    pdf_path: Path,
    config: AppConfig,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """Run the full ingestion pipeline: validate -> load -> fixed-size chunk."""
    pages = load_pdf_documents(pdf_path, config)
    return split_documents_fixed_size(
        documents=pages,
        chunk_size=chunk_size if chunk_size is not None else config.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else config.chunk_overlap,
    )
