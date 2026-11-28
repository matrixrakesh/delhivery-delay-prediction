"""Domain-specific exception hierarchy for the delay prediction system."""

from __future__ import annotations


class DelhiveryDelayError(Exception):
    """Base exception for all application-level errors."""


class ConfigurationError(DelhiveryDelayError):
    """Raised when configuration values or paths are invalid."""


class DataIngestionError(DelhiveryDelayError):
    """Raised when reading or writing external datasets fails."""


class DataValidationError(DelhiveryDelayError):
    """Raised when input records violate required schema or integrity rules."""


class ModelTrainingError(DelhiveryDelayError):
    """Raised when model fitting, tuning, or evaluation fails."""


class ModelNotFoundError(DelhiveryDelayError):
    """Raised when serialized model artifacts are missing or unreadable."""


class PredictionError(DelhiveryDelayError):
    """Raised when scoring or operational action assignment fails."""


class APIValidationError(DelhiveryDelayError):
    """Raised when an HTTP API request payload is malformed or invalid."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code
