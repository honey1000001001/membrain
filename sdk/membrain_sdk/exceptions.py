"""MemBrain SDK custom exceptions."""


class MemBrainAPIError(Exception):
    """Raised when the MemBrain API returns a non-2xx response."""

    def __init__(self, status_code: int, message: str, details: dict | None = None):
        self.status_code = status_code
        self.message = message
        self.details = details or {}
        super().__init__(f"[{status_code}] {message}")

    def __repr__(self) -> str:
        return f"MemBrainAPIError(status_code={self.status_code}, message={self.message!r})"


class MemBrainConnectionError(Exception):
    """Raised when a connection to the MemBrain API cannot be established."""

    def __init__(self, message: str, original_exception: Exception | None = None):
        self.original_exception = original_exception
        super().__init__(message)
