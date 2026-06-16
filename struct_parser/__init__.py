"""struct-parser: turn LLM text into validated Pydantic objects, with self-repair."""

from .exceptions import MaxRepairsExceeded, ParseError
from .extract import extract_json
from .parser import StructParser
from .repair import parse_with_repair
from .strategies import ExtractionStrategy, PromptedStrategy, ToolCallStrategy

__all__ = [
    "StructParser",
    "ExtractionStrategy",
    "PromptedStrategy",
    "ToolCallStrategy",
    "parse_with_repair",
    "extract_json",
    "ParseError",
    "MaxRepairsExceeded",
]

__version__ = "0.1.0"
