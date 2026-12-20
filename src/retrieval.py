"""Hybrid retrieval pipeline combining FAISS dense search and BM25 lexical search."""

from __future__ import annotations

import logging
import math
import json
import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, List, Tuple

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import PrivateAttr
from rank_bm25 import BM25Okapi
import faiss
import numpy as np

from src.config import AppConfig
from src.exceptions import ConfigurationError, RetrievalError
from src.security import (
    compute_sha256,
    resolve_safe_path,
    verify_index_integrity,
    write_index_manifest,
)

logger = logging.getLogger(__name__)


class FAISSVectorStore(VectorStore):
    """Minimal LangChain VectorStore backed by FAISS, without community packages."""

    def __init__(
        self,
        documents: list[Document],
        embeddings: Embeddings,
        index: faiss.Index | None = None,
    ) -> None:
        self._documents = documents
        self._embeddings = embeddings
        self._index = index

    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> "FAISSVectorStore":
        del kwargs
        metadatas = metadatas or [{} for _ in texts]
        if len(metadatas) != len(texts):
            raise ValueError("The number of metadatas must match the number of texts.")
        documents = [
            Document(
                id=document_id,
                page_content=text,
                metadata=metadata,
            )
            for text, metadata, document_id in zip(
                texts,
                metadatas,
                ids or [None] * len(texts),
                strict=False,
            )
        ]
        vectors = cls._embed_documents(embedding, texts)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(documents=documents, embeddings=embedding, index=index)

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings,
        **kwargs: Any,
    ) -> "FAISSVectorStore":
        return cls.from_texts(
            texts=[document.page_content for document in documents],
            embedding=embedding,
            metadatas=[document.metadata for document in documents],
            ids=[document.id for document in documents] if any(document.id for document in documents) else None,
            **kwargs,
        )

    @staticmethod
    def _embed_documents(embedding: Embeddings, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(
            embedding.embed_documents(texts),
            dtype="float32",
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RetrievalError("Embedding provider returned invalid document vectors.")
        faiss.normalize_L2(vectors)
        return vectors

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        del kwargs
        text_list = list(texts)
        metadata_list = metadatas or [{} for _ in text_list]
        if len(metadata_list) != len(text_list):
            raise ValueError("The number of metadatas must match the number of texts.")
        vectors = self._embed_documents(self._embeddings, text_list)
        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif self._index.d != vectors.shape[1]:
            raise RetrievalError("Cannot add vectors with a different embedding dimension.")
        self._index.add(vectors)

        returned_ids: list[str] = []
        for offset, (text, metadata) in enumerate(zip(text_list, metadata_list, strict=False)):
            document_id = ids[offset] if ids else None
            self._documents.append(
                Document(id=document_id, page_content=text, metadata=metadata)
            )
            returned_ids.append(document_id or str(len(self._documents) - 1))
        return returned_ids

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        del ids, kwargs
        raise NotImplementedError("Deleting from this cached FAISS store is not supported.")

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        requested = set(ids)
        return [
            document
            for document in self._documents
            if document.id is not None and document.id in requested
        ]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        del kwargs
        return [document for document, _ in self._search_with_score(query, k)]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        del kwargs
        return self._search_with_score(query, k)

    def _search_with_score(
        self,
        query: str,
        k: int,
    ) -> list[tuple[Document, float]]:
        if self._index is None or not self._documents:
            return []
        if k < 1:
            return []
        vector = np.asarray(
            self._embeddings.embed_query(query),
            dtype="float32",
        ).reshape(1, -1)
        if vector.shape[1] != self._index.d:
            raise RetrievalError("Query embedding dimension does not match the FAISS index.")
        faiss.normalize_L2(vector)
        result_count = min(k, len(self._documents))
        scores, indexes = self._index.search(vector, result_count)
        results: list[tuple[Document, float]] = []
        for index, score in zip(indexes[0], scores[0], strict=False):
            if 0 <= index < len(self._documents):
                results.append((self._documents[index], float(score)))
        return results

    def save_local(self, folder_path: str, index_name: str = "index") -> None:
        if self._index is None:
            raise RetrievalError("Cannot save an empty FAISS index.")
        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(folder / f"{index_name}.faiss"))
        document_payload = [
            {
                "page_content": document.page_content,
                "metadata": document.metadata,
                "id": document.id,
            }
            for document in self._documents
        ]
        (folder / "documents.json").write_text(
            json.dumps(document_payload, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load_local(
        cls,
        folder_path: str,
        embeddings: Embeddings,
        *,
        index_name: str = "index",
    ) -> "FAISSVectorStore":
        folder = Path(folder_path)
        index_path = folder / f"{index_name}.faiss"
        documents_path = folder / "documents.json"
        if not index_path.is_file() or not documents_path.is_file():
            raise RetrievalError("The cached FAISS files are incomplete.")
        index = faiss.read_index(str(index_path))
        payload = json.loads(documents_path.read_text(encoding="utf-8"))
        documents = [
            Document(
                id=item.get("id"),
                page_content=item["page_content"],
                metadata=item.get("metadata", {}),
            )
            for item in payload
        ]
        if index.ntotal != len(documents):
            raise RetrievalError("The cached FAISS index and document store are inconsistent.")
        return cls(documents=documents, embeddings=embeddings, index=index)


class BM25Retriever(BaseRetriever):
    """Lightweight LangChain-compatible BM25 retriever using rank-bm25."""

    documents: List[Document]
    k: int = 5
    _bm25: BM25Okapi = PrivateAttr()

    def __init__(self, documents: List[Document], k: int = 5, **kwargs):
        super().__init__(documents=documents, k=k, **kwargs)
        tokenized_corpus = [
            document.page_content.lower().split()
            for document in self.documents
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_documents(cls, documents: List[Document], k: int = 5) -> "BM25Retriever":
        if not documents:
            raise RetrievalError("Cannot initialize BM25Retriever with empty documents.")
        return cls(documents=documents, k=k)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        del run_manager
        if not query.strip():
            return []
        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        if not any(scores):
            scores = np.asarray([
                sum(term in document.page_content.lower() for term in tokenized_query)
                for document in self.documents
            ], dtype="float32")
        ranked_indexes = sorted(
            range(len(self.documents)),
            key=lambda index: scores[index],
            reverse=True,
        )
        return [
            self.documents[index]
            for index in ranked_indexes[: max(1, self.k)]
        ]


def build_embeddings(config: AppConfig) -> Embeddings:
    """Create the configured LangChain embedding model instance."""
    provider = config.embedding_provider.lower()
    if provider == "openai":
        if not config.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai."
            )
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=config.openai_embedding_model,
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            timeout=config.llm_timeout_seconds,
            max_retries=config.llm_max_retries,
        )

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.hf_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ConfigurationError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Choose 'huggingface' or 'openai'."
    )


def _index_subdir(config: AppConfig, pdf_path: Path, chunk_size: int, chunk_overlap: int) -> Path:
    pdf_hash = compute_sha256(pdf_path)[:12]
    if config.embedding_provider.lower() == "openai":
        embedding_model = config.openai_embedding_model
    else:
        embedding_model = config.hf_embedding_model
    identity = f"{config.embedding_provider.lower()}:{embedding_model}"
    model_hash = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    folder_name = (
        f"{config.embedding_provider.lower()}_{model_hash}_{pdf_hash}"
        f"_{chunk_size}_{chunk_overlap}"
    )
    return resolve_safe_path(config.index_dir, folder_name)


def build_or_load_faiss_store(
    chunks: List[Document],
    pdf_path: Path,
    config: AppConfig,
    embeddings: Embeddings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> FAISSVectorStore:
    """Build a FAISS vector store or load a SHA-256-verified cached copy."""
    if not chunks:
        raise RetrievalError("Cannot build FAISS index from empty chunks.")

    eff_size = chunk_size if chunk_size is not None else config.chunk_size
    eff_overlap = chunk_overlap if chunk_overlap is not None else config.chunk_overlap

    try:
        emb = embeddings or build_embeddings(config)
        cache_dir = _index_subdir(config, pdf_path, eff_size, eff_overlap)

        if cache_dir.exists() and verify_index_integrity(cache_dir):
            logger.info("Loading integrity-verified FAISS index from %s", cache_dir.name)
            return FAISSVectorStore.load_local(
                str(cache_dir),
                emb,
            )

        logger.info("Building fresh FAISS index for %d chunks...", len(chunks))
        vector_store = FAISSVectorStore.from_documents(chunks, emb)
        cache_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(cache_dir))
        write_index_manifest(cache_dir)
        return vector_store
    except ConfigurationError:
        raise
    except Exception as exc:
        logger.exception("Failed to initialize FAISS vector store")
        raise RetrievalError(
            "Could not build or load the vector index. Check embedding model configuration."
        ) from exc



def build_hybrid_retriever(
    chunks: List[Document],
    vector_store: FAISSVectorStore,
    top_k: int = 5,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_c: int = 60,
) -> EnsembleRetriever:
    """Combine dense (FAISS) and sparse (BM25) retrievers using Weighted RRF."""

    if not chunks:
        raise RetrievalError("Cannot initialize BM25Retriever with empty chunks.")

    if top_k < 1:
        raise RetrievalError("top_k must be at least 1.")

    if not all(
        math.isfinite(weight) and weight >= 0
        for weight in (dense_weight, bm25_weight)
    ):
        raise RetrievalError(
            "Retriever weights must be finite and non-negative."
        )

    total_weight = dense_weight + bm25_weight

    if total_weight <= 0:
        raise RetrievalError(
            "At least one retriever weight must be greater than zero."
        )

    if rrf_c < 1:
        raise RetrievalError("rrf_c must be at least 1.")

    norm_dense = dense_weight / total_weight
    norm_bm25 = bm25_weight / total_weight

    try:
        dense_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = top_k

        return EnsembleRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            weights=[norm_dense, norm_bm25],
            c=rrf_c,
        )

    except Exception as exc:
        logger.exception("Failed to create hybrid EnsembleRetriever")
        raise RetrievalError(
            "Failed to initialize hybrid retrieval pipeline."
        ) from exc


def retrieve_documents(
    retriever: EnsembleRetriever,
    query: str,
    top_k: int = 5,
) -> List[Document]:
    """Execute a hybrid retrieval query and return the top-k fused documents."""
    try:
        docs = retriever.invoke(query)
    except Exception as exc:
        logger.exception("Hybrid retrieval failed for query")
        raise RetrievalError("Error occurred while searching the document index.") from exc
    return docs[:top_k]


def normalize_weights(dense_weight: float, bm25_weight: float) -> Tuple[float, float]:
    """Normalize retriever weights so they sum to 1.0."""
    total = dense_weight + bm25_weight
    if total <= 0:
        return (0.5, 0.5)
    return (round(dense_weight / total, 2), round(bm25_weight / total, 2))
