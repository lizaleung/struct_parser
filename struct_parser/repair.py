"""The self-repair loop — struct-parser's headline feature.

When a model returns malformed or wrongly-typed output, we don't just fail. We
feed the *exact* validation error back into the conversation and ask the model
to correct itself, up to ``max_repairs`` times. This recovers from the most
common real-world failures: a year returned as ``"2023"`` instead of ``2023``,
a missing field, a number wrapped in prose.
"""

from __future__ import annotations

import json
from typing import Any, Callable, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .exceptions import MaxRepairsExceeded
from .extract import extract_json

# llm-client's Message type. Imported lazily-safely so the module can still be
# imported (and the pure-Python helpers tested) without llm-client installed.
try:  # pragma: no cover - exercised indirectly
    from llm_client.types import Message
except Exception:  # pragma: no cover

    class Message(BaseModel):  # type: ignore[no-redef]
        role: str
        content: str


T = TypeVar("T", bound=BaseModel)


def format_error(exc: Exception) -> str:
    """Render a validation/parse error as concise, model-actionable feedback."""
    if isinstance(exc, ValidationError):
        lines = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "(root)"
            lines.append(f"- field '{loc}': {err['msg']} (got: {err.get('input')!r})")
        return "The JSON failed validation with these errors:\n" + "\n".join(lines)
    return f"Could not parse JSON from your response: {exc}"


def run_repair_loop(
    produce: Callable[[Optional[str]], Any],
    validate: Callable[[Any], T],
    *,
    max_repairs: int,
    schema_name: str = "value",
    render: Callable[[Any], str] = str,
) -> T:
    """Generic produce → validate → repair engine shared by both strategies.

    Args:
        produce: ``produce(feedback)`` calls the model and returns its raw
            output. ``feedback`` is ``None`` on the first attempt, otherwise the
            formatted error from the previous attempt (so ``produce`` can append
            it to the conversation before re-prompting).
        validate: turns raw output into a validated model, raising
            ``ValidationError`` or ``ValueError`` on failure.
        max_repairs: number of *additional* attempts after the first. Total
            model calls = ``max_repairs + 1``.
        schema_name: used in the error message.
        render: turns raw output into a string for the diagnostic history.

    Raises:
        MaxRepairsExceeded: when every attempt fails validation.
    """
    history: List[str] = []
    last_error: Optional[str] = None
    feedback: Optional[str] = None

    for _ in range(max_repairs + 1):
        raw = produce(feedback)
        history.append(render(raw))
        try:
            return validate(raw)
        except (ValidationError, ValueError) as exc:
            last_error = format_error(exc)
            feedback = last_error

    raise MaxRepairsExceeded(
        f"Failed to extract a valid {schema_name} after {max_repairs + 1} attempt(s). "
        f"Last error: {last_error}",
        attempts=max_repairs + 1,
        last_error=last_error,
        last_output=history[-1] if history else None,
        history=history,
    )


def _build_prompt(prompt: str, schema: Type[BaseModel]) -> str:
    """Compose the initial prompted-JSON instruction with the schema injected."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        f"{prompt}\n\n"
        "Extract the requested information and respond with a single JSON object "
        "that conforms exactly to this JSON Schema:\n\n"
        f"{schema_json}\n\n"
        "Respond with ONLY the JSON object — no prose, no markdown fences, no "
        "explanation. Use the correct JSON types (numbers as numbers, not strings)."
    )


def _repair_message(feedback: str, schema: Type[BaseModel]) -> str:
    """The correction prompt appended to the conversation after a failure."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        f"{feedback}\n\n"
        "Correct the issues and return the full JSON object again, conforming to "
        f"this schema:\n\n{schema_json}\n\n"
        "Respond with ONLY the corrected JSON object — no prose, no markdown fences."
    )


def parse_with_repair(
    client: Any,
    prompt: str,
    schema: Type[T],
    max_repairs: int = 2,
    *,
    strict: bool = True,
) -> T:
    """Prompted-JSON extraction with the self-repair loop.

    Injects ``schema.model_json_schema()`` into the prompt, calls the model,
    extracts JSON from whatever comes back, and validates it against ``schema``.
    On ``ValidationError``/``ValueError`` it appends the model's bad output plus
    the error to the conversation and re-prompts for corrected JSON-only,
    raising :class:`MaxRepairsExceeded` after ``max_repairs`` failed repairs.
    """
    messages: List[Message] = [Message(role="user", content=_build_prompt(prompt, schema))]
    # Holds the most recent raw model text so produce() can append it as the
    # assistant turn before the correction message.
    state = {"last_text": None}

    def produce(feedback: Optional[str]) -> str:
        if feedback is not None:
            if state["last_text"] is not None:
                messages.append(Message(role="assistant", content=state["last_text"]))
            messages.append(Message(role="user", content=_repair_message(feedback, schema)))
        response = client.complete(messages)
        state["last_text"] = response.content
        return response.content

    def validate(text: str) -> T:
        data = extract_json(text)
        return schema.model_validate(data, strict=strict)

    return run_repair_loop(
        produce,
        validate,
        max_repairs=max_repairs,
        schema_name=schema.__name__,
    )
