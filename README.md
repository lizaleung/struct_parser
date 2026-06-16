# struct-parser

**Turn unreliable LLM text into validated Pydantic objects — and automatically repair the output when the model gets it wrong.**

LLMs return *text*. You want *typed data*. The gap between them is full of `` ```json `` fences, prose preambles, trailing commas, and fields that come back as `"2023"` when you asked for an `int`. `struct-parser` closes that gap: it extracts JSON from messy output, validates it against your Pydantic model, and — when validation fails — feeds the exact error back to the model and asks it to fix itself.

```python
from llm_client import get_client
from pydantic import BaseModel
from struct_parser import StructParser

class FinancialMetrics(BaseModel):
    revenue_usd: float
    net_income_usd: float
    fiscal_year: int

parser = StructParser(get_client("anthropic"), strategy="tool_call")
metrics = parser.parse("In fiscal 2023, revenue was $383.3B and net income $97.0B.", FinancialMetrics)
# FinancialMetrics(revenue_usd=383300000000.0, net_income_usd=97000000000.0, fiscal_year=2023)
```

## Install

```bash
pip install struct-parser
```

`struct-parser` depends on [`llm-client`](../llm_client) (an unpublished sibling library). Until it's published, install it editable from its checkout first:

```bash
pip install -e ../llm_client
pip install -e .
```

## The headline feature: the self-repair loop

When the model returns output that doesn't validate, `struct-parser` doesn't give up. It appends the validation error to the conversation and re-prompts for a corrected response, up to `max_repairs` times (default 2).

### Before — without repair

The model returns the fiscal year as a *string*. Your `int` field rejects it, and extraction fails:

```python
# Model returns: {"revenue_usd": 383.3e9, "net_income_usd": 97.0e9, "fiscal_year": "2023"}
FinancialMetrics.model_validate(data, strict=True)
# pydantic.ValidationError: fiscal_year: Input should be a valid integer [input_value='2023']
#   -> your pipeline crashes
```

### After — with repair

`struct-parser` catches the error, tells the model exactly what went wrong, and the model fixes it:

```python
parser = StructParser(get_client("anthropic"), max_repairs=2)
metrics = parser.parse(prompt, FinancialMetrics)

# Attempt 1 — model returns: {..., "fiscal_year": "2023"}   ← string, rejected
#   struct-parser appends to the conversation:
#     "The JSON failed validation with these errors:
#      - field 'fiscal_year': Input should be a valid integer (got: '2023')
#      Correct the issues and return the full JSON object again."
# Attempt 2 — model returns: {..., "fiscal_year": 2023}      ← int, valid ✅
#
# metrics.fiscal_year == 2023   (type: int)
```

If every attempt fails, `struct-parser` raises `MaxRepairsExceeded`, which carries the full diagnostic trail (`.attempts`, `.last_error`, `.last_output`, `.history`) so you can log *why* it failed.

> **Why strict validation by default?** `struct-parser` validates in Pydantic **strict mode** (`strict=True`), so a string `"2023"` is *caught and repaired* rather than silently coerced. Silent coercion can mask genuine extraction mistakes; repairing keeps the model honest. Pass `strict=False` to `StructParser(...)` to opt into Pydantic's lax coercion if you prefer.

## Strategies

`struct-parser` ships two extraction strategies.

| Strategy | Model support | Reliability | Latency | How it works |
|---|---|---|---|---|
| `tool_call` *(default)* | Models with native tool/function calling (Claude, GPT-4o, …) | **Highest** — provider-constrained decoding guarantees schema-shaped JSON | Lowest — one call, no JSON cleanup needed | Passes your schema as a *forced* tool call; reads structured arguments back |
| `prompted` | **Any** model | Good — depends on the model following instructions | Slightly higher — JSON often needs extraction/repair | Injects `schema.model_json_schema()` into the prompt and asks for JSON-only |

```python
StructParser(client, strategy="tool_call")   # most reliable
StructParser(client, strategy="prompted")     # works with any model
```

Both strategies run the same self-repair loop on top.

## Examples

See the [`examples/`](examples/) directory.

### SEC filing → `FinancialMetrics`

The flagship case: pull headline numbers out of a noisy 10-K excerpt (numbers in prose, units, footnote markers) into a typed model. See [`examples/extract_filing.py`](examples/extract_filing.py).

```python
class FinancialMetrics(BaseModel):
    revenue_usd: float
    net_income_usd: float
    fiscal_year: int

parser = StructParser(get_client("anthropic"), strategy="tool_call")
metrics = parser.parse(f"Extract metrics from this filing:\n\n{FILING_SNIPPET}", FinancialMetrics)
```

### Resume → `Candidate`

Parse free-form resume text into structured fields with the universal `prompted` strategy. See [`examples/extract_resume.py`](examples/extract_resume.py).

```python
class Candidate(BaseModel):
    name: str
    years_experience: int
    skills: list[str]

parser = StructParser(get_client("anthropic"), strategy="prompted")
candidate = parser.parse(f"Parse this resume:\n\n{RESUME_TEXT}", Candidate)
```

## API

```python
StructParser(client, strategy="tool_call" | "prompted", max_repairs=2, *, strict=True)
    .parse(prompt: str, schema: type[BaseModel]) -> BaseModel
```

- **`client`** — an `llm-client` client from `get_client(...)`, or any object with the same `complete(messages, **kwargs)` contract.
- **`strategy`** — `"tool_call"`, `"prompted"`, or a pre-built `ExtractionStrategy` instance.
- **`max_repairs`** — self-repair retries after the first attempt. Total model calls ≤ `max_repairs + 1`.
- **`strict`** — Pydantic strict validation (see above).

Lower-level building blocks are exported too:

```python
from struct_parser import extract_json, parse_with_repair, MaxRepairsExceeded, ParseError

extract_json(messy_text)                          # -> dict/list, or raises ValueError
parse_with_repair(client, prompt, schema, max_repairs=2)   # the prompted repair loop
```

## A note on the `llm-client` dependency and tool calling

`struct-parser` is built on top of `llm-client`'s unified `complete(messages)` interface. However, `llm-client`'s `LLMResponse` currently exposes only `.content` (assistant text) — **it does not surface native tool-call arguments**. So:

- The **`prompted`** strategy uses `llm-client` directly (it only needs `.content`).
- The **`tool_call`** strategy reaches *through* `llm-client` to the underlying SDK object (`client._client`) and issues a forced tool call against the raw Anthropic / OpenAI SDK, then reads the structured arguments back. Provider is auto-detected from the wrapped SDK client.

If a client *does* expose tool calls — i.e. `client.complete(messages, tools=[...])` returns a response with a `.tool_calls` list — `struct-parser` uses that generic interface instead. (This is also the seam the test suite exercises with mock clients.) If `llm-client` later adds first-class tool-call support to `LLMResponse`, the `tool_call` strategy will pick it up through that generic path with no API changes here.

## Scope & limitations

**What this library is:** a thin, honest reliability layer for *extraction* — getting validated structured data out of text the model already has. It is deliberately small.

- **Repair is not magic.** If the source text genuinely lacks the information, the model can't invent it, and you'll hit `MaxRepairsExceeded`. Repair fixes *formatting and type* mistakes far better than it fixes *missing facts*.
- **Each repair is another model call.** `max_repairs=2` means up to 3 calls (and 3× cost/latency) in the worst case. Tune it for your budget.
- **`tool_call` depends on a private attribute (`client._client`).** Because `llm-client` doesn't expose tool calls yet, the raw-SDK path is coupled to `llm-client`'s internals and to the Anthropic/OpenAI SDK shapes. Only Anthropic and OpenAI raw paths are implemented; Gemini and other providers fall back to `prompted`. The raw-SDK paths are covered by the example scripts (live calls), not by unit tests.
- **No streaming, no async, no batching.** `parse()` is synchronous and one-shot.
- **No automatic schema simplification.** Very large or deeply nested schemas are passed through as-is; extremely complex schemas may exceed what smaller models handle reliably — prefer `tool_call` there.
- **Strict mode trade-off.** Strict validation catches more (good for repair) but will reject genuinely-coercible values you might have been happy with. Use `strict=False` if you'd rather coerce than repair.

## Development

```bash
pip install -e ../llm_client      # the sibling dependency
pip install -e ".[dev]"
pytest
```

## License

MIT
