import pytest

from config.settings import ConfigurationError, load_settings


def test_missing_keys_give_helpful_messages():
    settings = load_settings({"OPENROUTER_API_KEY": "  "})
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        settings.require_llm()
    with pytest.raises(ConfigurationError, match="TAVILY_API_KEY"):
        settings.require_search()


def test_missing_model_gives_helpful_message():
    with pytest.raises(ConfigurationError, match="OPENROUTER_MODEL"):
        load_settings({"OPENROUTER_API_KEY": "k"}).require_llm()


def test_one_search_provider_is_enough():
    assert load_settings({"EXA_API_KEY": "k"}).require_search() == ["exa"]


def test_keys_are_hidden_when_printed():
    settings = load_settings({"OPENROUTER_API_KEY": "secret-value"})
    assert "secret-value" not in repr(settings)


def test_retry_limit_cannot_exceed_two():
    with pytest.raises(ConfigurationError, match="MAX_RESEARCH_RETRIES"):
        load_settings({"MAX_RESEARCH_RETRIES": "10"})
