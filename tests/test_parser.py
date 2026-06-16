"""End-to-end StructParser tests for both strategies, with mocked clients."""

import json
from typing import List

import pytest
from pydantic import BaseModel

from mocks import SequencedTextClient, SequencedToolClient
from struct_parser import MaxRepairsExceeded, StructParser
from struct_parser.strategies import PromptedStrategy


class Candidate(BaseModel):
    name: str
    years_experience: int
    skills: List[str]


class FinancialMetrics(BaseModel):
    revenue_usd: float
    net_income_usd: float
    fiscal_year: int


# -- prompted strategy -----------------------------------------------------


def test_prompted_strategy_end_to_end():
    client = SequencedTextClient(
        [json.dumps({"name": "Ada", "years_experience": 7, "skills": ["python", "ml"]})]
    )
    parser = StructParser(client, strategy="prompted")
    result = parser.parse("Parse this resume", Candidate)
    assert result == Candidate(name="Ada", years_experience=7, skills=["python", "ml"])


def test_prompted_strategy_injects_schema_into_prompt():
    client = SequencedTextClient(
        [json.dumps({"name": "Ada", "years_experience": 7, "skills": ["python"]})]
    )
    StructParser(client, strategy="prompted").parse("Parse this resume", Candidate)

    sent = client.calls[0]["messages"][0].content
    # The JSON schema (property names) must be injected into the prompt.
    assert "years_experience" in sent
    assert "properties" in sent


def test_prompted_strategy_repairs_type_error():
    client = SequencedTextClient(
        [
            # fiscal_year as string -> rejected by strict mode
            json.dumps({"revenue_usd": 1.0, "net_income_usd": 0.5, "fiscal_year": "2023"}),
            json.dumps({"revenue_usd": 1.0, "net_income_usd": 0.5, "fiscal_year": 2023}),
        ]
    )
    parser = StructParser(client, strategy="prompted", max_repairs=2)
    result = parser.parse("Extract metrics", FinancialMetrics)
    assert result.fiscal_year == 2023
    assert len(client.calls) == 2


# -- tool_call strategy ----------------------------------------------------


def test_tool_call_strategy_end_to_end():
    client = SequencedToolClient(
        [{"name": "Bob", "years_experience": 3, "skills": ["go"]}]
    )
    parser = StructParser(client, strategy="tool_call")
    result = parser.parse("Parse this resume", Candidate)
    assert result == Candidate(name="Bob", years_experience=3, skills=["go"])
    # tools= must have been passed to the client.
    assert "tools" in client.calls[0]["kwargs"]


def test_tool_call_strategy_repairs_type_error():
    client = SequencedToolClient(
        [
            {"revenue_usd": 1.0, "net_income_usd": 0.5, "fiscal_year": "2023"},
            {"revenue_usd": 1.0, "net_income_usd": 0.5, "fiscal_year": 2023},
        ]
    )
    parser = StructParser(client, strategy="tool_call", max_repairs=2)
    result = parser.parse("Extract metrics", FinancialMetrics)
    assert result.fiscal_year == 2023
    assert len(client.calls) == 2


def test_tool_call_strategy_accepts_json_string_arguments():
    # Simulate a provider that returns tool arguments as a JSON string.
    client = SequencedToolClient(
        [json.dumps({"name": "Cy", "years_experience": 1, "skills": ["rust"]})]
    )
    result = StructParser(client, strategy="tool_call").parse("x", Candidate)
    assert result.name == "Cy"


def test_tool_call_strategy_raises_when_never_valid():
    bad = {"revenue_usd": 1.0, "net_income_usd": 0.5, "fiscal_year": "2023"}
    client = SequencedToolClient([bad] * 5)
    parser = StructParser(client, strategy="tool_call", max_repairs=1)
    with pytest.raises(MaxRepairsExceeded):
        parser.parse("Extract metrics", FinancialMetrics)
    assert len(client.calls) == 2


# -- configuration ---------------------------------------------------------


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        StructParser(SequencedTextClient([]), strategy="nonsense")


def test_accepts_strategy_instance():
    client = SequencedTextClient(
        [json.dumps({"name": "Di", "years_experience": 2, "skills": ["c"]})]
    )
    parser = StructParser(client, strategy=PromptedStrategy(client))
    assert parser.parse("x", Candidate).name == "Di"
