"""Mock clients used across the test suite.

These mimic the slice of the llm-client contract that struct-parser depends on,
without making any network calls. They deliberately omit a ``_client`` attribute
so that :class:`ToolCallStrategy` takes its generic (``.tool_calls``) path rather
than reaching for a raw SDK.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List


class SequencedTextClient:
    """Returns queued ``.content`` strings from ``complete()``, one per call.

    Used for the prompted / JSON-in-text path. Records every call so tests can
    assert that repair feedback was appended to the conversation.
    """

    def __init__(self, contents: List[str]) -> None:
        self._contents = list(contents)
        self.calls: List[Dict[str, Any]] = []
        self.model = "mock-model"

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self._contents:
            raise AssertionError("complete() called more times than expected")
        return SimpleNamespace(content=self._contents.pop(0), model=self.model)


class SequencedToolClient:
    """Exposes tool calls on its response — the generic tool-call interface.

    Each queued item is a ``dict`` of tool arguments (or, to simulate a provider
    that returns a JSON string, a ``str``).
    """

    def __init__(self, args_list: List[Any]) -> None:
        self._args = list(args_list)
        self.calls: List[Dict[str, Any]] = []
        self.model = "mock-model"

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self._args:
            raise AssertionError("complete() called more times than expected")
        tool_call = SimpleNamespace(arguments=self._args.pop(0))
        return SimpleNamespace(content=None, tool_calls=[tool_call])
