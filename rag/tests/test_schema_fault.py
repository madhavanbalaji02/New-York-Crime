"""A reply that did not fit the form: the log names the field and the rule, and nothing the model or the user wrote."""

import asyncio
import logging
from types import SimpleNamespace

import groq
import httpx
import pytest
from pydantic import ValidationError

from nyc_crime_rag import llm
from nyc_crime_rag.agent import Plan

HEAD = ("Generated JSON does not match the expected schema. Please adjust your prompt. See 'failed_generation' for more details. "
        "Error: jsonschema: ")
SECRET = "my neighbor Jane Roe at 12 Elm Street"


def rejected(tail, **more):
    body = {"error": {"message": HEAD + tail, "code": "json_validate_failed", "failed_generation": SECRET, **more}}
    return groq.BadRequestError("x", response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=body)


@pytest.mark.parametrize("tail, want", [
    ("'/constraints/3/kind' does not validate with /properties/constraints/items/properties/kind/enum: value must be one of \"dataset\"", "constraints[].kind:enum"),
    ("'/updates/0/slot' does not validate with /properties/updates/items/properties/slot/enum: value must be one of \"sex\"", "updates[].slot:enum"),
    ("'' does not validate with /required: missing properties: 'about_arrests'", "about_arrests:required"),
    (f"'/{SECRET}' does not validate with /additionalProperties: additionalProperties '{SECRET}' not allowed", "?:additionalProperties"),
    (f"'' does not validate with /required: missing properties: '{SECRET}'", "?:required"),
    (SECRET, "unknown"),
])
def test_only_our_own_field_and_rule_names_are_recorded(tail, want):
    got = llm.schema_fault(rejected(tail), Plan)
    assert got == want and "Jane" not in got


def test_a_reply_our_own_parser_rejects_is_named_the_same_way():
    with pytest.raises(ValidationError) as e:
        Plan(standalone_question=SECRET, intent=SECRET)
    assert llm.schema_fault(e.value, Plan) == "intent:enum"


def test_the_log_line_holds_the_field_and_no_content(caplog, monkeypatch):
    monkeypatch.setattr(llm, "model_names", lambda: ["m"])
    monkeypatch.setattr(llm, "settings", lambda: SimpleNamespace(rate_limit_max_wait_s=0))

    async def call(_name):
        raise rejected("'/updates/0/slot' does not validate with /properties/updates/items/properties/slot/enum: value must be one of \"sex\"")

    with caplog.at_level(logging.WARNING), pytest.raises(llm.StructuredOutputFailed):
        asyncio.run(llm._with_models(call, Plan))
    assert "field=updates[].slot:enum" in caplog.text and "Jane" not in caplog.text and "value must" not in caplog.text
