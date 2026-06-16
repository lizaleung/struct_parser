"""Prompted-JSON extraction — works with any model.

Injects the Pydantic schema into the prompt, asks for JSON, then extracts and
validates it (with self-repair). No native tool-calling required, so it works
with every provider and every model, at the cost of some reliability.
"""

from __future__ import annotations

from typing import Any, Type

from ..repair import parse_with_repair
from .base import ExtractionStrategy, T


class PromptedStrategy(ExtractionStrategy):
    """Schema-in-prompt extraction. The universal fallback."""

    def __init__(self, client: Any, *, strict: bool = True) -> None:
        self.client = client
        self.strict = strict

    def parse(self, prompt: str, schema: Type[T], max_repairs: int = 2) -> T:
        return parse_with_repair(
            self.client,
            prompt,
            schema,
            max_repairs=max_repairs,
            strict=self.strict,
        )
