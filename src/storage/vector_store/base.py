"""
Abstract base class for vector store implementations.
Ported from rag-web-ui: backend/app/services/vector_store/base.py
"""
from abc import ABC, abstractmethod
from typing import List, Any
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class BaseVectorStore(ABC):
    """Abstract base class for vector store implementations."""

    @abstractmethod
    def __init__(self, collection_name: str, embedding_function: Embeddings, **kwargs):
        """Initialize the vector store."""
        pass

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store. Returns list of doc IDs."""
        pass

    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """Delete documents from the vector store."""
        pass

    @abstractmethod
    def as_retriever(self, **kwargs: Any):
        """Return a retriever interface for the vector store."""
        pass

    @abstractmethod
    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[Document]:
        """Search for similar documents."""
        pass

    @abstractmethod
    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[tuple]:
        """Search for similar documents with score. Returns List of (Document, score)."""
        pass

    @abstractmethod
    def delete_collection(self) -> None:
        """Delete the entire collection."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of documents in the collection."""
        pass
