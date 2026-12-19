"""Custom exception hierarchy for clear, structured error handling."""


class RAGAppError(Exception):
    """Base exception for all application-level errors."""


class ConfigurationError(RAGAppError):
    """Raised when required configuration or API keys are missing/invalid."""


class SecurityValidationError(RAGAppError):
    """Raised when an uploaded file, path, or user query fails security checks."""


class IngestionError(RAGAppError):
    """Raised when loading, validating, chunking, or indexing a PDF fails."""


class RetrievalError(RAGAppError):
    """Raised when building or querying the hybrid retriever fails."""


class GenerationError(RAGAppError):
    """Raised when LLM response generation fails or times out."""
