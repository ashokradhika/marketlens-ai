"""The only place that talks to OpenRouter.

Agents call `ask_structured(llm, SomeModel, ...)` and get back a validated
SomeModel object, never loose text that has to be parsed.
"""

import json
import time
from threading import Lock
from typing import TypeVar

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult
from langchain_openrouter import ChatOpenRouter
from pydantic import BaseModel, ValidationError

from config.settings import ConfigurationError, Settings
from models.schemas import RunUsage

MODELS_URL = "https://openrouter.ai/api/v1/models"

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """The LLM could not be reached or did not return usable structured data."""


class UsageCounter(BaseCallbackHandler):
    """Adds up the tokens and cost of every AI call in one run."""

    def __init__(self):
        self._lock = Lock()  # agents call the LLM from several threads
        self._started = time.monotonic()
        self._calls = self._input = self._output = 0
        self._cost: float | None = None

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        message = response.generations[0][0].message
        tokens = message.usage_metadata or {}
        cost = message.response_metadata.get("cost")
        with self._lock:
            self._calls += 1
            self._input += tokens.get("input_tokens", 0)
            self._output += tokens.get("output_tokens", 0)
            if cost is not None:
                self._cost = (self._cost or 0) + cost

    def summary(self, model: str) -> RunUsage:
        with self._lock:
            return RunUsage(
                model=model,
                llm_calls=self._calls,
                input_tokens=self._input,
                output_tokens=self._output,
                cost_usd=self._cost,
                seconds=time.monotonic() - self._started,
            )


def create_llm(
    settings: Settings, model: str | None = None, usage: UsageCounter | None = None
) -> ChatOpenRouter:
    """Build the chat model. Pass `model` to override the one in .env."""
    api_key, default_model = settings.require_llm()
    return ChatOpenRouter(
        model=model or default_model,
        api_key=api_key,
        timeout=settings.request_timeout_seconds * 1000,  # this library uses milliseconds
        max_retries=2,
        callbacks=[usage] if usage else None,
        # Only route to hosts that support everything we ask for, including
        # structured output. Otherwise a host may silently ignore the schema.
        openrouter_provider={"require_parameters": True},
    )


def ask_structured(llm: BaseChatModel, schema: type[T], system: str, user: str) -> T:
    """Ask the LLM a question and get the answer as a validated `schema` object.

    An answer in the wrong shape is retried once. Every failure becomes an
    LLMError, so agents only need to handle one kind of error.
    """
    structured_llm = llm.with_structured_output(schema, method="json_schema", strict=True)
    for _ in range(2):
        try:
            result = structured_llm.invoke([("system", system), ("human", user)])
        except (OutputParserException, ValidationError):
            continue
        except Exception as error:  # network, key, credit and model errors
            raise LLMError(f"OpenRouter call failed: {_explain(error)}") from error
        if isinstance(result, schema):
            return result
    raise LLMError(f"The model did not return a valid {schema.__name__} after 2 attempts.")


def _explain(error: Exception) -> str:
    """OpenRouter hides the real reason inside the response, so dig it out."""
    text = f"{type(error).__name__}: {error}"
    try:
        details = json.loads(error.body)["error"]["metadata"]["raw"]
        return f"{text}. Provider: {json.loads(details)['error']['message']}"
    except (AttributeError, KeyError, TypeError, ValueError):
        return text


def check_model_supports_structured_output(model: str) -> None:
    """Check OpenRouter's public model list. Free: needs no key, uses no tokens."""
    response = httpx.get(MODELS_URL, timeout=20)
    response.raise_for_status()
    models = {item["id"]: item for item in response.json()["data"]}
    if model not in models:
        raise ConfigurationError(
            f"OPENROUTER_MODEL '{model}' was not found on OpenRouter. "
            "Copy the exact ID from https://openrouter.ai/models"
        )
    if "structured_outputs" not in models[model].get("supported_parameters", []):
        raise ConfigurationError(
            f"OPENROUTER_MODEL '{model}' does not support structured outputs. "
            "Choose another model, for example anthropic/claude-haiku-5.5"
        )
