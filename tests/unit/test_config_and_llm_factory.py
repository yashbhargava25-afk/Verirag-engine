"""Unit tests for Settings validation and LLMFactory provider switching."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.core.llm import LLMFactory


def test_settings_reject_overlap_gte_chunk_size():
    with pytest.raises(ValidationError):
        Settings(chunk_size=500, chunk_overlap=500)


def test_llm_factory_requires_api_key_for_gemini_and_openai():
    gemini_settings = Settings(llm_provider="gemini", gemini_api_key=None)
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        LLMFactory.create_llm(gemini_settings)

    openai_settings = Settings(llm_provider="openai", openai_api_key=None)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        LLMFactory.create_llm(openai_settings)


def test_llm_factory_active_name_reflects_provider():
    assert LLMFactory.active_llm_name(Settings(llm_provider="gemini")) == "gemini:gemini-2.5-flash"
    assert LLMFactory.active_llm_name(Settings(llm_provider="openai")) == "openai:gpt-4o-mini"
    assert LLMFactory.active_llm_name(Settings(llm_provider="ollama")) == "ollama:llama3.2"


def test_llm_factory_instantiates_all_supported_providers():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_ollama import ChatOllama
    from langchain_openai import ChatOpenAI

    gemini = LLMFactory.create_llm(Settings(llm_provider="gemini", gemini_api_key="dummy-key"))
    assert isinstance(gemini, ChatGoogleGenerativeAI)

    openai = LLMFactory.create_llm(Settings(llm_provider="openai", openai_api_key="dummy-key"))
    assert isinstance(openai, ChatOpenAI)

    ollama = LLMFactory.create_llm(Settings(llm_provider="ollama"))
    assert isinstance(ollama, ChatOllama)
