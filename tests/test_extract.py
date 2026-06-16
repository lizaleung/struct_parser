"""Tests for extract_json against messy real-world model output."""

import json

import pytest

from struct_parser.extract import extract_json


def test_fenced_json():
    text = '```json\n{"revenue_usd": 383285000000.0, "fiscal_year": 2023}\n```'
    assert extract_json(text) == {"revenue_usd": 383285000000.0, "fiscal_year": 2023}


def test_untagged_fence():
    text = '```\n{"name": "Ada", "skills": ["python", "ml"]}\n```'
    assert extract_json(text) == {"name": "Ada", "skills": ["python", "ml"]}


def test_json_embedded_in_prose():
    text = (
        'Sure! Based on the filing, here is the data you asked for:\n'
        '{"revenue_usd": 100.0, "fiscal_year": 2022}\n'
        "Let me know if you need anything else."
    )
    assert extract_json(text) == {"revenue_usd": 100.0, "fiscal_year": 2022}


def test_prose_with_braces_before_json():
    # A stray brace in prose should not break extraction of the real object.
    text = 'Here {is} the result: {"a": 1, "b": 2}'
    assert extract_json(text) == {"a": 1, "b": 2}


def test_trailing_commas_object():
    text = '{"a": 1, "b": 2,}'
    assert extract_json(text) == {"a": 1, "b": 2}


def test_trailing_commas_nested():
    text = '{"items": [1, 2, 3,], "meta": {"x": 1,},}'
    assert extract_json(text) == {"items": [1, 2, 3], "meta": {"x": 1}}


def test_trailing_commas_in_fence():
    text = '```json\n{"skills": ["a", "b",],}\n```'
    assert extract_json(text) == {"skills": ["a", "b"]}


def test_double_encoded_json():
    inner = {"fiscal_year": 2023, "revenue_usd": 5.0}
    # The model returned a JSON *string* whose content is itself JSON.
    text = json.dumps(json.dumps(inner))
    assert extract_json(text) == inner


def test_double_encoded_inside_fence():
    inner = {"x": 1}
    text = "```json\n" + json.dumps(json.dumps(inner)) + "\n```"
    assert extract_json(text) == inner


def test_bare_array():
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_braces_inside_string_values():
    text = '{"note": "use {curly} braces", "n": 1}'
    assert extract_json(text) == {"note": "use {curly} braces", "n": 1}


def test_no_json_present_raises():
    with pytest.raises(ValueError):
        extract_json("I'm sorry, I cannot help with that request.")


def test_empty_input_raises():
    with pytest.raises(ValueError):
        extract_json("")


def test_none_input_raises():
    with pytest.raises(ValueError):
        extract_json(None)


def test_prefers_complete_object_over_fragment():
    text = 'prefix {"full": {"nested": 1}} suffix'
    assert extract_json(text) == {"full": {"nested": 1}}
