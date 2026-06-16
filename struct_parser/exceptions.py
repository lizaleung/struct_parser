"""Exceptions raised by struct-parser."""

from __future__ import annotations

from typing import List, Optional


class ParseError(Exception):
    """Base class for all struct-parser errors.

    Raised (directly or via a subclass) when text cannot be turned into a
    validated model instance.
    """


class MaxRepairsExceeded(ParseError):
    """Raised when the self-repair loop exhausts its retry budget.

    Carries the diagnostic trail so callers can log *why* extraction failed:
    the number of attempts made, the final validation error, the last raw
    model output, and (when available) the full history of raw outputs.
    """

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_error: Optional[str] = None,
        last_output: Optional[str] = None,
        history: Optional[List[str]] = None,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error
        self.last_output = last_output
        self.history = history or []
