"""The public entry point: :class:`StructParser`."""

from __future__ import annotations

from typing import Any, Type, Union

from .strategies.base import ExtractionStrategy, T
from .strategies.prompted import PromptedStrategy
from .strategies.tool_call import ToolCallStrategy

_STRATEGIES = {
    "tool_call": ToolCallStrategy,
    "prompted": PromptedStrategy,
}


class StructParser:
    """Convert LLM text output into validated Pydantic objects, with self-repair.

    Example::

        from llm_client import get_client
        from struct_parser import StructParser

        parser = StructParser(get_client("anthropic"), strategy="tool_call")
        metrics = parser.parse("Apple FY2023: revenue $383.3B ...", FinancialMetrics)

    Args:
        client: an ``llm-client`` client (from ``get_client(...)``), or any
            object satisfying the same ``complete(messages, **kwargs)`` contract.
        strategy: ``"tool_call"`` (native function-calling, most reliable) or
            ``"prompted"`` (schema-in-prompt, works with any model). You may also
            pass a pre-built :class:`ExtractionStrategy` instance.
        max_repairs: number of self-repair retries after the first attempt.
        strict: when ``True`` (default), validation uses Pydantic strict mode so
            type mismatches (e.g. ``"2023"`` for an ``int`` field) are caught and
            repaired rather than silently coerced. Set ``False`` to allow
            Pydantic's lax coercion.
    """

    def __init__(
        self,
        client: Any,
        strategy: Union[str, ExtractionStrategy] = "tool_call",
        max_repairs: int = 2,
        *,
        strict: bool = True,
    ) -> None:
        self.client = client
        self.max_repairs = max_repairs
        self.strategy = self._resolve_strategy(strategy, client, strict)

    @staticmethod
    def _resolve_strategy(
        strategy: Union[str, ExtractionStrategy],
        client: Any,
        strict: bool,
    ) -> ExtractionStrategy:
        if isinstance(strategy, ExtractionStrategy):
            return strategy
        try:
            cls = _STRATEGIES[strategy]
        except KeyError:
            choices = ", ".join(_STRATEGIES)
            raise ValueError(
                f"Unknown strategy {strategy!r}. Choose from: {choices}."
            )
        return cls(client, strict=strict)

    def parse(self, prompt: str, schema: Type[T]) -> T:
        """Extract a validated ``schema`` instance from the model's response.

        Raises:
            MaxRepairsExceeded: if validation never succeeds within the budget.
        """
        return self.strategy.parse(prompt, schema, self.max_repairs)
