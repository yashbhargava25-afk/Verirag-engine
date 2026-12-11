"""Provider-agnostic factory for LLM and Embedding models driven by Settings."""

import logging
from typing import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings
from app.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def _require_secret(value: str | None, env_var_name: str, provider: str) -> str:
    if not value:
        raise ConfigurationError(
            f"{env_var_name} must be set when using the '{provider}' provider."
        )
    return value


def _build_gemini_llm(settings: Settings) -> BaseChatModel:
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-google-genai is required for LLM_PROVIDER=gemini."
        ) from exc

    api_key = _require_secret(
        settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
        "GEMINI_API_KEY",
        "gemini",
    )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_tokens,
    )


def _build_openai_llm(settings: Settings) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-openai is required for LLM_PROVIDER=openai."
        ) from exc

    api_key = _require_secret(
        settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
        "OPENAI_API_KEY",
        "openai",
    )
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=api_key,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def _build_ollama_llm(settings: Settings) -> BaseChatModel:
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-ollama is required for LLM_PROVIDER=ollama."
        ) from exc

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        num_predict=settings.llm_max_tokens,
    )


def _build_huggingface_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-huggingface is required for EMBEDDING_PROVIDER=huggingface."
        ) from exc

    return HuggingFaceEmbeddings(model_name=settings.huggingface_embedding_model)


def _build_openai_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-openai is required for EMBEDDING_PROVIDER=openai."
        ) from exc

    api_key = _require_secret(
        settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
        "OPENAI_API_KEY",
        "openai",
    )
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=api_key,
    )


def _build_gemini_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-google-genai is required for EMBEDDING_PROVIDER=gemini."
        ) from exc

    api_key = _require_secret(
        settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
        "GEMINI_API_KEY",
        "gemini",
    )
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=api_key,
    )


def _build_ollama_embeddings(settings: Settings) -> Embeddings:
    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError as exc:
        raise ConfigurationError(
            "langchain-ollama is required for EMBEDDING_PROVIDER=ollama."
        ) from exc

    return OllamaEmbeddings(
        model=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )


_LLM_BUILDERS: dict[str, Callable[[Settings], BaseChatModel]] = {
    "gemini": _build_gemini_llm,
    "openai": _build_openai_llm,
    "ollama": _build_ollama_llm,
}

_EMBEDDING_BUILDERS: dict[str, Callable[[Settings], Embeddings]] = {
    "huggingface": _build_huggingface_embeddings,
    "openai": _build_openai_embeddings,
    "gemini": _build_gemini_embeddings,
    "ollama": _build_ollama_embeddings,
}


class LLMFactory:
    """Factory that constructs LangChain ChatModel and Embeddings instances from Settings."""

    @staticmethod
    def create_llm(settings: Settings) -> BaseChatModel:
        """Instantiate the configured chat model provider."""
        builder = _LLM_BUILDERS.get(settings.llm_provider)
        if builder is None:
            raise ConfigurationError(f"Unsupported LLM provider: {settings.llm_provider}")
        logger.info("Initializing LLM provider '%s'", settings.llm_provider)
        return builder(settings)

    @staticmethod
    def create_embeddings(settings: Settings) -> Embeddings:
        """Instantiate the configured embedding model provider."""
        builder = _EMBEDDING_BUILDERS.get(settings.embedding_provider)
        if builder is None:
            raise ConfigurationError(
                f"Unsupported embedding provider: {settings.embedding_provider}"
            )
        logger.info("Initializing embedding provider '%s'", settings.embedding_provider)
        return builder(settings)

    @staticmethod
    def active_llm_name(settings: Settings) -> str:
        """Return a human-readable identifier for the active LLM provider and model."""
        model_map = {
            "gemini": settings.gemini_model,
            "openai": settings.openai_model,
            "ollama": settings.ollama_model,
        }
        return f"{settings.llm_provider}:{model_map.get(settings.llm_provider, 'unknown')}"
