"""Offline tests: no real network calls and no API credits used."""

import json

import httpx
import pytest
from pydantic import BaseModel

from config.settings import ConfigurationError, load_settings
from services import llm_service
from services.llm_service import (
    LLMError,
    _explain,
    ask_structured,
    check_model_supports_structured_output,
    create_llm,
)


class Answer(BaseModel):
    value: int


class FakeLLM:
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema, method, strict):
        assert method == "json_schema" and strict
        return self

    def invoke(self, messages):
        return self.result


def test_create_llm_uses_settings_and_allows_override():
    settings = load_settings(
        {"OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "a/b", "REQUEST_TIMEOUT_SECONDS": "30"}
    )
    llm = create_llm(settings)
    assert llm.model_name == "a/b"
    assert llm.request_timeout == 30_000
    assert create_llm(settings, model="c/d").model_name == "c/d"


def test_ask_structured_returns_model_or_raises():
    assert ask_structured(FakeLLM(Answer(value=1)), Answer, "s", "u").value == 1
    with pytest.raises(LLMError, match="Answer"):
        ask_structured(FakeLLM(None), Answer, "s", "u")


def test_model_capability_check(monkeypatch):
    body = {
        "data": [
            {"id": "good/model", "supported_parameters": ["structured_outputs"]},
            {"id": "basic/model", "supported_parameters": []},
        ]
    }
    monkeypatch.setattr(
        llm_service.httpx,
        "get",
        lambda url, timeout: httpx.Response(200, json=body, request=httpx.Request("GET", url)),
    )
    check_model_supports_structured_output("good/model")
    with pytest.raises(ConfigurationError, match="does not support"):
        check_model_supports_structured_output("basic/model")
    with pytest.raises(ConfigurationError, match="not found"):
        check_model_supports_structured_output("missing/model")


def test_provider_reason_is_shown():
    error = RuntimeError("Provider returned error")
    raw = json.dumps({"error": {"message": "Grammar is too large"}})
    error.body = json.dumps({"error": {"metadata": {"raw": raw}}})
    assert "Grammar is too large" in _explain(error)
    assert _explain(RuntimeError("down")) == "RuntimeError: down"
