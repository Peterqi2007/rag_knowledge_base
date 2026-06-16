"""
Chroma vector store implementation with local persistence.
Ported from rag-web-ui: backend/app/services/vector_store/chroma.py
Adapted to use local persistent client (no server required).
"""
import os
import logging
from typing import List, Any
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
import chromadb

from .base import BaseVectorStore

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """Chroma vector store with local persistence."""

    def __init__(
        self,
        collection_name: str,
        embedding_function: Embeddings,
        persist_directory: str = None,
        **kwargs
    ):
        """
        Initialize Chroma vector store with local persistence.

        Args:
            collection_name: Name of the collection
            embedding_function: Embedding function to use
            persist_directory: Optional directory for persistence.
                               Defaults to {COZE_WORKSPACE_PATH}/chroma_db
        """
        if persist_directory is None:
            # Cloud deployments have read-only workspace; /tmp is always writable.
            # Strategy: use /tmp/chroma_db as the live directory.
            # If workspace has pre-built data, copy it to /tmp on first use.
            workspace = os.getenv("COZE_WORKSPACE_PATH", ".")
            src_dir = os.path.join(workspace, "chroma_db")
            persist_directory = "/tmp/chroma_db"

            if not os.path.exists(persist_directory) or not os.listdir(persist_directory):
                if os.path.exists(src_dir) and os.listdir(src_dir):
                    import shutil
                    logger.info(f"Copying ChromaDB data from {src_dir} to {persist_directory}")
                    if os.path.exists(persist_directory):
                        shutil.rmtree(persist_directory)
                    shutil.copytree(src_dir, persist_directory)

        os.makedirs(persist_directory, exist_ok=True)

        self._persist_directory = persist_directory
        self._collection_name = collection_name
        self._embedding_function = embedding_function

        self._client = chromadb.PersistentClient(path=persist_directory)

        self._store = Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=embedding_function,
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to Chroma. Returns list of generated IDs."""
        return self._store.add_documents(documents)

    def delete(self, ids: List[str]) -> None:
        """Delete documents from Chroma."""
        self._store.delete(ids)

    def as_retriever(self, **kwargs: Any):
        """Return a retriever interface."""
        return self._store.as_retriever(**kwargs)

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[Document]:
        """Search for similar documents in Chroma."""
        return self._store.similarity_search(query, k=k, **kwargs)

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[tuple]:
        """
        Search for similar documents with relevance score.

        Chroma uses cosine distance (0=identical, 2=opposite).
        We convert to similarity score (1 - distance/2) for compatibility.
        Returns List of (Document, score).
        """
        results = self._store.similarity_search_with_score(query, k=k, **kwargs)
        return results

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        try:
            self._client.delete_collection(self._collection_name)
        except Exception as e:
            logger.warning(f"Failed to delete collection {self._collection_name}: {e}")

    def count(self) -> int:
        """Return the number of documents in the collection."""
        try:
            collection = self._client.get_collection(self._collection_name)
            return collection.count()
        except Exception:
            return 0
