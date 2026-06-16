"""Tests for the self-repair loop — struct-parser's headline feature."""

import json

import pytest
from pydantic import BaseModel

from mocks import SequencedTextClient
from struct_parser import MaxRepairsExceeded, parse_with_repair


class FinancialMetrics(BaseModel):
    revenue_usd: float
    fiscal_year: int


def _json(**kwargs) -> str:
    return json.dumps(kwargs)


def test_recovers_after_one_repair():
    # First response has fiscal_year as a string (rejected by strict mode),
    # second response fixes it.
    client = SequencedTextClient(
        [
            _json(revenue_usd=383.3, fiscal_year="2023"),
            _json(revenue_usd=383.3, fiscal_year=2023),
        ]
    )
    result = parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=2)

    assert result == FinancialMetrics(revenue_usd=383.3, fiscal_year=2023)
    assert len(client.calls) == 2  # one failure, one successful repair


def test_recovers_from_no_json_then_valid():
    client = SequencedTextClient(
        [
            "I'm sorry, I can't find that information.",
            _json(revenue_usd=10.0, fiscal_year=2021),
        ]
    )
    result = parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=1)
    assert result.fiscal_year == 2021


def test_error_is_appended_to_conversation():
    client = SequencedTextClient(
        [
            _json(revenue_usd=1.0, fiscal_year="2023"),
            _json(revenue_usd=1.0, fiscal_year=2023),
        ]
    )
    parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=2)

    # The second call's conversation must contain the assistant's bad output and
    # a follow-up user message carrying the validation error.
    second_messages = client.calls[1]["messages"]
    roles = [m.role for m in second_messages]
    assert roles == ["user", "assistant", "user"]
    assert "failed validation" in second_messages[-1].content
    assert "fiscal_year" in second_messages[-1].content


def test_raises_max_repairs_exceeded_when_never_valid():
    # Always returns invalid output.
    client = SequencedTextClient([_json(revenue_usd=1.0, fiscal_year="2023")] * 5)

    with pytest.raises(MaxRepairsExceeded) as exc_info:
        parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=2)

    err = exc_info.value
    assert err.attempts == 3  # initial + 2 repairs
    assert len(client.calls) == 3
    assert err.last_error is not None
    assert "fiscal_year" in err.last_error
    assert len(err.history) == 3


def test_max_repairs_zero_means_single_attempt():
    client = SequencedTextClient([_json(revenue_usd=1.0, fiscal_year="2023")])

    with pytest.raises(MaxRepairsExceeded) as exc_info:
        parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=0)

    assert exc_info.value.attempts == 1
    assert len(client.calls) == 1


def test_succeeds_on_first_attempt_no_repair():
    client = SequencedTextClient([_json(revenue_usd=5.0, fiscal_year=2020)])
    result = parse_with_repair(client, "Extract metrics", FinancialMetrics, max_repairs=2)
    assert result.fiscal_year == 2020
    assert len(client.calls) == 1


def test_lax_mode_coerces_without_repair():
    # In non-strict mode, "2023" coerces to int and no repair is needed.
    client = SequencedTextClient([_json(revenue_usd=5.0, fiscal_year="2023")])
    result = parse_with_repair(
        client, "Extract metrics", FinancialMetrics, max_repairs=2, strict=False
    )
    assert result.fiscal_year == 2023
    assert len(client.calls) == 1
