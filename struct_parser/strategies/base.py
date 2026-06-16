"""The extraction-strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ExtractionStrategy(ABC):
    """Turns a prompt + a Pydantic schema into a validated model instance.

    Concrete strategies differ in *how* they coax structure out of the model
    (native tool-calling vs. prompted JSON) but share the same contract and the
    same self-repair loop.
    """

    @abstractmethod
    def parse(self, prompt: str, schema: Type[T], max_repairs: int = 2) -> T:
        """Extract a validated ``schema`` instance from the model's response.

        Raises:
            MaxRepairsExceeded: if validation never succeeds within the budget.
        """
        raise NotImplementedError
