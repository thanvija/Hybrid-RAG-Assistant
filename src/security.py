"""Security utilities for file validation, path safety, query sanitization, and index integrity."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from src.exceptions import SecurityValidationError

PDF_MAGIC_HEADER = b"%PDF-"
_FILENAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from a user-supplied filename."""
    base_name = Path(filename).name.strip()
    cleaned = _FILENAME_SANITIZE_RE.sub("_", base_name).strip(". ")
    if not cleaned:
        raise SecurityValidationError("Invalid filename provided.")
    if not cleaned.lower().endswith(".pdf"):
        raise SecurityValidationError("Only PDF files (.pdf) are allowed.")
    return cleaned


def resolve_safe_path(base_dir: Path, target_name: str) -> Path:
    """Resolve a path strictly inside base_dir, blocking path traversal attempts."""
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / target_name).resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise SecurityValidationError("Path traversal attempt detected.")
    return resolved_target


def validate_pdf_bytes(data: bytes, filename: str, max_bytes: int) -> str:
    """Validate uploaded PDF size, extension, filename, and magic bytes."""
    safe_name = sanitize_filename(filename)
    if not data:
        raise SecurityValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise SecurityValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB."
        )
    if not data.startswith(PDF_MAGIC_HEADER):
        raise SecurityValidationError(
            "File content does not match a valid PDF header."
        )
    return safe_name


def validate_pdf_file(pdf_path: Path, max_bytes: int) -> None:
    """Validate an existing PDF file on disk before ingestion."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise SecurityValidationError(f"PDF file not found: {pdf_path.name}")
    if pdf_path.suffix.lower() != ".pdf":
        raise SecurityValidationError("Only PDF files (.pdf) are supported.")
    file_size = pdf_path.stat().st_size
    if file_size == 0:
        raise SecurityValidationError("The PDF file is empty.")
    if file_size > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise SecurityValidationError(
            f"PDF exceeds the maximum allowed size of {max_mb} MB."
        )
    with pdf_path.open("rb") as fh:
        header = fh.read(len(PDF_MAGIC_HEADER))
    if header != PDF_MAGIC_HEADER:
        raise SecurityValidationError(
            "File does not appear to be a valid PDF document."
        )


def sanitize_query(query: str, max_chars: int = 1000) -> str:
    """Normalize and bound user query text to prevent empty/abusive inputs."""
    if not isinstance(query, str):
        raise SecurityValidationError("Query must be a text string.")
    cleaned = _CONTROL_CHARS_RE.sub("", query).strip()
    if not cleaned:
        raise SecurityValidationError("Please enter a non-empty question.")
    if len(cleaned) > max_chars:
        raise SecurityValidationError(
            f"Question is too long ({len(cleaned)} chars). Maximum is {max_chars}."
        )
    return cleaned


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for integrity verification."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_index_integrity(index_dir: Path, manifest_name: str = "index.sha256") -> bool:
    """Verify FAISS local files match their recorded SHA-256 hashes before loading."""
    manifest_path = index_dir / manifest_name
    if not manifest_path.exists():
        return False

    expected: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("  ", maxsplit=1)
        if len(parts) == 2:
            expected[parts[1]] = parts[0]

    required_files = ["index.faiss", "documents.json"]
    for rel_name in required_files:
        file_path = index_dir / rel_name
        if rel_name not in expected or not file_path.exists():
            return False
        if compute_sha256(file_path) != expected[rel_name]:
            return False
    return True


def write_index_manifest(index_dir: Path, manifest_name: str = "index.sha256") -> None:
    """Record SHA-256 checksums for saved FAISS index files."""
    lines: list[str] = []
    for rel_name in ["index.faiss", "documents.json"]:
        file_path = index_dir / rel_name
        if file_path.exists():
            lines.append(f"{compute_sha256(file_path)}  {rel_name}")
    (index_dir / manifest_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
