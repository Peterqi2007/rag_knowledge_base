"""
Embedding factory - creates embedding instances based on environment config.
Ported from rag-web-ui: backend/app/services/embedding/embedding_factory.py
Supports: OpenAI-compatible, DashScope, Ollama, HuggingFace local models.
"""
import os
import json
import logging
from typing import Optional
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# Default config path
DEFAULT_EMBEDDING_CFG_PATH = "config/embedding_cfg.json"


def _load_embedding_config() -> dict:
    """Load embedding config from file or env vars."""
    workspace = os.getenv("COZE_WORKSPACE_PATH", ".")
    cfg_path = os.path.join(workspace, DEFAULT_EMBEDDING_CFG_PATH)

    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load embedding config: {e}")

    return {}


class EmbeddingFactory:
    """Factory for creating embedding instances.

    Configuration priority:
    1. embedding_cfg.json config file
    2. Environment variables
    3. Sensible defaults

    Supported providers:
    - openai: OpenAI or OpenAI-compatible APIs (e.g., doubao, deepseek)
    - dashscope: Alibaba DashScope
    - ollama: Local Ollama server
    - huggingface: Local HuggingFace models
    """

    @staticmethod
    def create(provider: Optional[str] = None) -> Embeddings:
        """
        Create an embeddings instance.

        Args:
            provider: Embedding provider name.
                      If None, reads from EMBEDDINGS_PROVIDER env var or config.
                      Supported: "openai", "dashscope", "ollama", "huggingface"

        Returns:
            An Embeddings instance
        """
        cfg = _load_embedding_config()

        # Determine provider
        if provider is None:
            provider = os.getenv("EMBEDDINGS_PROVIDER", cfg.get("provider", "openai"))

        provider = provider.lower()
        logger.info(f"Creating embeddings: provider={provider}")

        if provider == "openai":
            return EmbeddingFactory._create_openai(cfg)
        elif provider == "dashscope":
            return EmbeddingFactory._create_dashscope(cfg)
        elif provider == "ollama":
            return EmbeddingFactory._create_ollama(cfg)
        elif provider == "huggingface":
            return EmbeddingFactory._create_huggingface(cfg)
        else:
            raise ValueError(f"Unsupported embedding provider: {provider}")

    @staticmethod
    def _create_openai(cfg: dict) -> Embeddings:
        """Create OpenAI-compatible embeddings (works with doubao, deepseek, etc.)."""
        api_key = os.getenv(
            "OPENAI_API_KEY",
            cfg.get("openai", {}).get("api_key", "sk-xxx")
        )
        api_base = os.getenv(
            "OPENAI_API_BASE",
            cfg.get("openai", {}).get("api_base", "https://api.openai.com/v1")
        )
        model = os.getenv(
            "OPENAI_EMBEDDINGS_MODEL",
            cfg.get("openai", {}).get("model", "text-embedding-ada-002")
        )

        logger.info(f"OpenAI embeddings: model={model}, base_url={api_base}")
        return OpenAIEmbeddings(
            openai_api_key=api_key,
            openai_api_base=api_base,
            model=model,
        )

    @staticmethod
    def _create_dashscope(cfg: dict) -> Embeddings:
        """Create DashScope embeddings."""
        try:
            from langchain_community.embeddings import DashScopeEmbeddings

            api_key = os.getenv(
                "DASH_SCOPE_API_KEY",
                cfg.get("dashscope", {}).get("api_key", "")
            )
            model = os.getenv(
                "DASH_SCOPE_EMBEDDINGS_MODEL",
                cfg.get("dashscope", {}).get("model", "text-embedding-v2")
            )
            return DashScopeEmbeddings(
                model=model,
                dashscope_api_key=api_key,
            )
        except ImportError:
            raise ImportError(
                "langchain_community is required for DashScope embeddings. "
                "Install with: pip install langchain-community"
            )

    @staticmethod
    def _create_ollama(cfg: dict) -> Embeddings:
        """Create Ollama local embeddings."""
        try:
            from langchain_ollama import OllamaEmbeddings

            base_url = os.getenv(
                "OLLAMA_API_BASE",
                cfg.get("ollama", {}).get("base_url", "http://localhost:11434")
            )
            model = os.getenv(
                "OLLAMA_EMBEDDINGS_MODEL",
                cfg.get("ollama", {}).get("model", "nomic-embed-text")
            )
            return OllamaEmbeddings(
                model=model,
                base_url=base_url,
            )
        except ImportError:
            raise ImportError(
                "langchain-ollama is required for Ollama embeddings. "
                "Install with: pip install langchain-ollama"
            )

    @staticmethod
    def _create_huggingface(cfg: dict) -> Embeddings:
        """Create HuggingFace local embeddings."""
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            model_name = os.getenv(
                "HUGGINGFACE_EMBEDDINGS_MODEL",
                cfg.get("huggingface", {}).get(
                    "model", "sentence-transformers/all-MiniLM-L6-v2"
                )
            )
            model_kwargs = {}
            api_key = os.getenv(
                "HUGGINGFACE_API_KEY",
                cfg.get("huggingface", {}).get("api_key", "")
            )
            if api_key:
                model_kwargs["token"] = api_key

            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs=model_kwargs,
            )
        except ImportError:
            raise ImportError(
                "langchain-huggingface is required for HuggingFace embeddings. "
                "Install with: pip install langchain-huggingface"
            )
