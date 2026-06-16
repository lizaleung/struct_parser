"""Extraction strategies for struct-parser."""

from .base import ExtractionStrategy
from .prompted import PromptedStrategy
from .tool_call import ToolCallStrategy

__all__ = ["ExtractionStrategy", "PromptedStrategy", "ToolCallStrategy"]
