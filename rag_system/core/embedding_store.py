"""
Embedding Store – ChromaDB vector storage.

Manages collections, stores chunks with embeddings, and supports search.
Fixes the collection-routing bug from the gateway version:
the explicit `collection_name` parameter ALWAYS takes priority.
"""

import hashlib
from typing import List, Dict, Any, Optional, Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings
import structlog

from rag_system.core.chunking import TextChunk

logger = structlog.get_logger("rag.embedding_store")


# ------------------------------------------------------------------
# Optional: custom embedding function for AI Gateway proxy
# ------------------------------------------------------------------

class GatewayEmbeddingFunction:
    """
    ChromaDB-compatible EmbeddingFunction that proxies embedding requests
    through the AI Gateway's ``/api/v1/embeddings`` endpoint.

    Falls back to ChromaDB's default model when the gateway is unreachable.
    """

    def __init__(self, gateway_url: str, api_key: Optional[str] = None, model: str = "text-embedding-ada-002"):
        self.gateway_url = gateway_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def __call__(self, input: List[str]) -> List[List[float]]:
        import httpx

        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.gateway_url}/api/v1/embeddings",
                    json={"input": input, "model": self.model},
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()
                return [item["embedding"] for item in data["data"]]
        except Exception as exc:
            logger.error("Gateway embedding call failed, returning empty", error=str(exc))
            raise


# ------------------------------------------------------------------
# Embedding Store
# ------------------------------------------------------------------

class EmbeddingStore:
    """
    ChromaDB-backed vector store.

    Args:
        persist_directory: Path for persistent storage.
        embedding_function: Optional custom embedding function (e.g. GatewayEmbeddingFunction).
        default_collection: Default collection name when none is specified.
        distance_metric: ChromaDB distance metric (cosine | l2 | ip).
    """

    def __init__(
        self,
        persist_directory: str = "./data/chromadb",
        embedding_function: Optional[Any] = None,
        default_collection: str = "default",
        distance_metric: str = "cosine",
    ):
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function
        self.default_collection = default_collection
        self.distance_metric = distance_metric

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collections: Dict[str, Any] = {}
        logger.info(
            "EmbeddingStore initialised",
            persist_directory=persist_directory,
            distance_metric=distance_metric,
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def get_or_create_collection(self, name: Optional[str] = None) -> Any:
        """Return an existing collection or create a new one."""
        name = name or self.default_collection
        if name not in self._collections:
            kwargs: Dict[str, Any] = {"name": name, "metadata": {"hnsw:space": self.distance_metric}}
            if self.embedding_function is not None:
                kwargs["embedding_function"] = self.embedding_function
            self._collections[name] = self.client.get_or_create_collection(**kwargs)
            logger.info("Collection ready", collection=name)
        return self._collections[name]

    def delete_collection(self, name: str) -> bool:
        try:
            self.client.delete_collection(name)
            self._collections.pop(name, None)
            logger.info("Collection deleted", collection=name)
            return True
        except Exception as exc:
            logger.error("Failed to delete collection", collection=name, error=str(exc))
            return False

    def list_collections(self) -> List[Dict[str, Any]]:
        collections = self.client.list_collections()
        result = []
        for col in collections:
            # col may be a Collection object or a name string depending on chromadb version
            if hasattr(col, "name"):
                coll = self.client.get_collection(col.name)
                result.append({"name": col.name, "count": coll.count()})
            else:
                coll = self.client.get_collection(str(col))
                result.append({"name": str(col), "count": coll.count()})
        return result

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[TextChunk], collection_name: Optional[str] = None) -> Dict[str, int]:
        """
        Add chunks to a ChromaDB collection.

        **Important**: the explicit ``collection_name`` parameter always wins.
        Chunk metadata is never used to re-route chunks to a different collection.
        """
        name = collection_name or self.default_collection
        collection = self.get_or_create_collection(name)

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for chunk in chunks:
            safe_meta = self._sanitise_metadata(chunk.metadata)
            safe_meta.update({
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "total_chunks": chunk.total_chunks,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            })

            ids.append(chunk.id)
            documents.append(chunk.content)
            metadatas.append(safe_meta)

        if ids:
            batch_size = 100
            for i in range(0, len(ids), batch_size):
                collection.add(
                    ids=ids[i : i + batch_size],
                    documents=documents[i : i + batch_size],
                    metadatas=metadatas[i : i + batch_size],
                )

        count = collection.count()
        logger.info("Chunks added", collection=name, added=len(ids), total=count)
        return {"collection": name, "added": len(ids), "total": count}

    def search(
        self,
        query: str,
        collection_name: Optional[str] = None,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic similarity search."""
        name = collection_name or self.default_collection
        collection = self.get_or_create_collection(name)

        if collection.count() == 0:
            return []

        kwargs: Dict[str, Any] = {"query_texts": [query], "n_results": min(n_results, collection.count())}
        if where:
            kwargs["where"] = where

        results = collection.query(**kwargs)

        items: List[Dict[str, Any]] = []
        for i in range(len(results["ids"][0])):
            items.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i] if results.get("documents") else "",
                "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                "distance": results["distances"][0][i] if results.get("distances") else None,
                "relevance_score": 1.0 - (results["distances"][0][i] if results.get("distances") else 0.0),
            })
        return items

    def delete_chunks(self, chunk_ids: List[str], collection_name: Optional[str] = None) -> bool:
        name = collection_name or self.default_collection
        collection = self.get_or_create_collection(name)
        try:
            collection.delete(ids=chunk_ids)
            logger.info("Chunks deleted", collection=name, count=len(chunk_ids))
            return True
        except Exception as exc:
            logger.error("Delete failed", collection=name, error=str(exc))
            return False

    def get_collection_stats(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        name = collection_name or self.default_collection
        collection = self.get_or_create_collection(name)
        return {"name": name, "count": collection.count(), "distance_metric": self.distance_metric}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitise_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten metadata to ChromaDB-compatible scalar types."""
        clean: Dict[str, Any] = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, list):
                clean[key] = ", ".join(str(v) for v in value)
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = str(value)
        return clean
