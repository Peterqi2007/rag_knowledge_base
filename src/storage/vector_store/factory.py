"""
Vector store factory - creates vector store instances based on config.
Ported from rag-web-ui: backend/app/services/vector_store/factory.py
"""
import os
import json
import logging
from typing import Dict, Type, Any
from langchain_core.embeddings import Embeddings

from .base import BaseVectorStore
from .chroma import ChromaVectorStore

logger = logging.getLogger(__name__)


class VectorStoreFactory:
    """Factory for creating vector store instances."""

    _stores: Dict[str, Type[BaseVectorStore]] = {
        "chroma": ChromaVectorStore,
    }

    @classmethod
    def create(
        cls,
        collection_name: str,
        embedding_function: Embeddings,
        store_type: str = "chroma",
        **kwargs: Any
    ) -> BaseVectorStore:
        """
        Create a vector store instance.

        Args:
            collection_name: Name of the collection (maps to dataset_name in this project)
            embedding_function: Embedding function to use
            store_type: Type of vector store (default: "chroma")
            **kwargs: Additional arguments passed to the vector store constructor

        Returns:
            An instance of the requested vector store

        Raises:
            ValueError: If store_type is not supported
        """
        store_class = cls._stores.get(store_type.lower())
        if not store_class:
            raise ValueError(
                f"Unsupported vector store type: {store_type}. "
                f"Supported types: {', '.join(cls._stores.keys())}"
            )

        logger.info(
            f"Creating {store_type} vector store: collection={collection_name}"
        )

        return store_class(
            collection_name=collection_name,
            embedding_function=embedding_function,
            **kwargs
        )

    @classmethod
    def register_store(
        cls, name: str, store_class: Type[BaseVectorStore]
    ) -> None:
        """Register a new vector store implementation."""
        cls._stores[name.lower()] = store_class
