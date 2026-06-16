"""Pull clean JSON out of messy LLM output.

LLMs rarely return a bare JSON document. They wrap it in ```json fences, prefix
it with prose ("Sure! Here's the data:"), add trailing commas, or even
double-encode it as a JSON string. ``extract_json`` is the single, well-tested
funnel that turns all of those into a Python object.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Matches a fenced code block, optionally tagged ```json / ```JSON / ```.
_FENCE_RE = re.compile(
    r"```(?:json|JSON)?\s*\n?(?P<body>.*?)```",
    re.DOTALL,
)


def extract_json(text: str) -> Any:
    """Extract and parse the first valid JSON value found in ``text``.

    Handles, in order of preference:

    * ```json … ``` fenced blocks (and untagged ``` fences)
    * a bare JSON document
    * JSON embedded in surrounding prose
    * trailing commas before ``}`` / ``]``
    * double-encoded JSON (a JSON string whose contents are themselves JSON)

    Returns the parsed Python object (typically a ``dict`` or ``list``).

    Raises:
        ValueError: if no parseable JSON value can be found.
    """
    if text is None or not str(text).strip():
        raise ValueError("Cannot extract JSON from empty input.")

    text = str(text)

    for candidate in _candidates(text):
        parsed = _try_parse(candidate)
        if parsed is not _SENTINEL:
            return _maybe_unwrap_double_encoded(parsed)

    raise ValueError(
        "No valid JSON found in the provided text. "
        f"First 200 chars: {text[:200]!r}"
    )


_SENTINEL = object()


def _candidates(text: str):
    """Yield progressively messier candidate substrings to attempt parsing.

    Ordered most-trustworthy first so the cleanest interpretation wins.
    """
    # 1. Fenced code blocks (```json ... ``` or plain ``` ... ```).
    for match in _FENCE_RE.finditer(text):
        yield match.group("body").strip()

    # 2. The whole string, trimmed.
    yield text.strip()

    # 3. Each balanced {...} / [...] span embedded in prose.
    for span in _balanced_spans(text):
        yield span


def _try_parse(candidate: str) -> Any:
    """Parse ``candidate`` as JSON, retrying once with trailing commas stripped.

    Returns the parsed value, or ``_SENTINEL`` if it is not valid JSON.
    """
    if not candidate or not candidate.strip():
        return _SENTINEL
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        pass
    repaired = _strip_trailing_commas(candidate)
    if repaired != candidate:
        try:
            return json.loads(repaired)
        except (json.JSONDecodeError, ValueError):
            pass
    return _SENTINEL


def _maybe_unwrap_double_encoded(value: Any) -> Any:
    """If ``value`` is a JSON string that itself decodes to JSON, unwrap it.

    Covers double-encoded output like ``"{\\"year\\": 2023}"`` which decodes
    to the *string* ``{"year": 2023}``, which then decodes to a dict.
    """
    seen = 0
    while isinstance(value, str) and seen < 5:
        stripped = value.strip()
        if not (stripped.startswith(("{", "[")) and stripped.endswith(("}", "]"))):
            break
        inner = _try_parse(stripped)
        if inner is _SENTINEL:
            break
        value = inner
        seen += 1
    return value


def _strip_trailing_commas(text: str) -> str:
    """Remove commas that immediately precede a closing ``}`` or ``]``."""
    return re.sub(r",(\s*[}\]])", r"\1", text)


def _balanced_spans(text: str):
    """Yield substrings that are balanced ``{...}`` or ``[...]`` spans.

    A lightweight bracket matcher that respects JSON string literals (so braces
    inside strings don't throw off the depth count). Yields the widest span
    starting at each opening bracket, longest spans first.
    """
    spans = []
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        depth = 0
        start = None
        in_string = False
        escape = False
        for i, ch in enumerate(text):
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == open_ch:
                if depth == 0:
                    start = i
                depth += 1
            elif ch == close_ch and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(text[start : i + 1])
                    start = None
    # Prefer the longest balanced spans (most complete documents) first.
    yield from sorted(spans, key=len, reverse=True)
