"""Native tool/function-calling extraction — the most reliable strategy.

The model is given the schema as a *tool* and forced to call it, so the
provider's own constrained-decoding machinery guarantees well-formed JSON that
matches the schema's shape. We still run the self-repair loop on top to catch
the residual cases (semantic type errors, enum mismatches).

A note on the dependency
------------------------
``llm-client``'s ``LLMResponse`` only exposes ``.content`` (assistant text); it
does not surface tool-call arguments. So for the real Anthropic/OpenAI clients
this strategy reaches through to the underlying SDK object (``client._client``)
and issues a forced tool call directly. Any other client that *does* expose
tool calls — i.e. ``client.complete(messages, tools=[...])`` returns a response
with a ``.tool_calls`` list — is used through that generic interface instead
(this is also the path the tests exercise with a mock client).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type

from ..repair import Message, run_repair_loop
from .base import ExtractionStrategy, T

DEFAULT_MAX_TOKENS = 1024


def pydantic_to_anthropic_tool(schema: Type[Any]) -> Dict[str, Any]:
    return {
        "name": schema.__name__,
        "description": (schema.__doc__ or f"Extract a {schema.__name__}.").strip(),
        "input_schema": schema.model_json_schema(),
    }


def pydantic_to_openai_tool(schema: Type[Any]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": schema.__name__,
            "description": (schema.__doc__ or f"Extract a {schema.__name__}.").strip(),
            "parameters": schema.model_json_schema(),
        },
    }


def _detect_raw_sdk(client: Any):
    """Return ``("anthropic"|"openai", raw_sdk_client)`` or ``(None, None)``."""
    raw = getattr(client, "_client", None)
    if raw is None:
        return None, None
    module = type(raw).__module__ or ""
    if module.startswith("anthropic"):
        return "anthropic", raw
    if module.startswith("openai"):
        return "openai", raw
    return None, None


def _coerce_args(value: Any) -> Dict[str, Any]:
    """Turn a tool-call's arguments (dict or JSON string) into a dict."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise ValueError(f"Unexpected tool-call argument type: {type(value).__name__}")


def _extract_generic_args(response: Any) -> Dict[str, Any]:
    """Pull arguments from a response that exposes ``.tool_calls``."""
    tool_calls = getattr(response, "tool_calls", None)
    if not tool_calls:
        raise ValueError("Model response contained no tool calls.")
    call = tool_calls[0]
    for attr in ("arguments", "input", "args"):
        if isinstance(call, dict) and attr in call:
            return _coerce_args(call[attr])
        if hasattr(call, attr):
            return _coerce_args(getattr(call, attr))
    raise ValueError("Could not find arguments on the tool call.")


class ToolCallStrategy(ExtractionStrategy):
    """Forced native tool-calling extraction."""

    def __init__(self, client: Any, *, strict: bool = True, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        self.client = client
        self.strict = strict
        self.max_tokens = max_tokens

    def parse(self, prompt: str, schema: Type[T], max_repairs: int = 2) -> T:
        messages: List[Message] = [Message(role="user", content=prompt)]
        state: Dict[str, Any] = {"last_args": None}

        def produce(feedback: Optional[str]) -> Dict[str, Any]:
            if feedback is not None:
                if state["last_args"] is not None:
                    messages.append(
                        Message(role="assistant", content=json.dumps(state["last_args"]))
                    )
                messages.append(
                    Message(
                        role="user",
                        content=f"{feedback}\n\nCall the tool again with corrected values.",
                    )
                )
            args = self._request_tool_call(messages, schema)
            state["last_args"] = args
            return args

        def validate(args: Dict[str, Any]) -> T:
            return schema.model_validate(args, strict=self.strict)

        return run_repair_loop(
            produce,
            validate,
            max_repairs=max_repairs,
            schema_name=schema.__name__,
            render=lambda a: json.dumps(a) if a is not None else "",
        )

    # -- transport ---------------------------------------------------------

    def _request_tool_call(self, messages: List[Message], schema: Type[Any]) -> Dict[str, Any]:
        provider, raw = _detect_raw_sdk(self.client)
        if provider == "anthropic":
            return self._anthropic_tool_call(raw, messages, schema)
        if provider == "openai":
            return self._openai_tool_call(raw, messages, schema)
        # Generic path: the client exposes tool calls on its response.
        response = self.client.complete(messages, tools=[pydantic_to_anthropic_tool(schema)])
        return _extract_generic_args(response)

    def _anthropic_tool_call(self, raw: Any, messages: List[Message], schema: Type[Any]) -> Dict[str, Any]:
        tool = pydantic_to_anthropic_tool(schema)
        response = raw.messages.create(
            model=getattr(self.client, "model", None),
            max_tokens=self.max_tokens,
            messages=[m.model_dump() for m in messages],
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
        )
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        raise ValueError("Anthropic response did not contain a tool_use block.")

    def _openai_tool_call(self, raw: Any, messages: List[Message], schema: Type[Any]) -> Dict[str, Any]:
        tool = pydantic_to_openai_tool(schema)
        response = raw.chat.completions.create(
            model=getattr(self.client, "model", None),
            messages=[m.model_dump() for m in messages],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": tool["function"]["name"]}},
        )
        tool_calls = response.choices[0].message.tool_calls
        if not tool_calls:
            raise ValueError("OpenAI response did not contain a tool call.")
        return _coerce_args(tool_calls[0].function.arguments)
