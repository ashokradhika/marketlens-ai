"""Reads settings from the .env file and explains clearly when one is missing."""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from models.schemas import SearchProviderName

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class ConfigurationError(Exception):
    """A required setting is missing or invalid. The message says how to fix it."""


class Settings(BaseModel):
    """All configuration in one place. SecretStr hides keys if this is printed."""

    model_config = ConfigDict(frozen=True)

    openrouter_api_key: SecretStr | None = None
    openrouter_model: str | None = None
    tavily_api_key: SecretStr | None = None
    exa_api_key: SecretStr | None = None
    context_dev_api_key: SecretStr | None = None

    # Cost and safety limits
    max_search_calls: int = Field(default=60, ge=1, le=500)
    max_research_retries: int = Field(default=2, ge=0, le=2)
    request_timeout_seconds: int = Field(default=120, ge=5, le=600)

    def require_llm(self) -> tuple[SecretStr, str]:
        """Return the OpenRouter key and model, or explain what is missing."""
        if self.openrouter_api_key is None:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is missing. Create a key at "
                "https://openrouter.ai/keys and add it to your .env file."
            )
        if self.openrouter_model is None:
            raise ConfigurationError(
                "OPENROUTER_MODEL is missing. Add a model ID to your .env file, "
                "for example: OPENROUTER_MODEL=anthropic/claude-haiku-5.5"
            )
        return self.openrouter_api_key, self.openrouter_model

    def configured_search_providers(self) -> list[SearchProviderName]:
        keys = {
            SearchProviderName.TAVILY: self.tavily_api_key,
            SearchProviderName.EXA: self.exa_api_key,
            SearchProviderName.CONTEXT_DEV: self.context_dev_api_key,
        }
        return [name for name, key in keys.items() if key is not None]

    def require_search(self) -> list[SearchProviderName]:
        providers = self.configured_search_providers()
        if not providers:
            raise ConfigurationError(
                "No search provider is configured. Add at least one of TAVILY_API_KEY, "
                "EXA_API_KEY or CONTEXT_DEV_API_KEY to your .env file."
            )
        return providers


def load_settings(env: Mapping[str, str | None] | None = None) -> Settings:
    """Load settings. Real environment variables win over the .env file.

    Tests pass their own `env` so they never read your real keys.
    """
    if env is None:
        env = {**dotenv_values(ENV_FILE), **os.environ}

    # A line such as "EXA_API_KEY=" gives an empty string: treat it as not set.
    values = {
        name: value.strip()
        for name in Settings.model_fields
        if (value := env.get(name.upper())) and value.strip()
    }
    try:
        return Settings.model_validate(values)
    except ValidationError as error:
        # Report names and reasons only, never the values, which could be secret.
        problems = "; ".join(
            f"{str(item['loc'][0]).upper()}: {item['msg']}" for item in error.errors()
        )
        raise ConfigurationError(f"Invalid setting in .env: {problems}") from None
