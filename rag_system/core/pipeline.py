"""
RAG Pipeline – orchestrates the full Retrieval-Augmented Generation flow.

Ingest → Chunk → Embed → Retrieve → Generate

All LLM and (optionally) embedding calls route through the AI Gateway.
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import structlog

from rag_system.core.ingestion import DocumentIngester, Document
from rag_system.core.chunking import ChunkingEngine, ChunkingStrategy, TextChunk
from rag_system.core.embedding_store import EmbeddingStore
from rag_system.core.retrieval import RetrievalEngine, RetrievalResponse, RerankStrategy
from rag_system.core.gateway_client import GatewayClient

logger = structlog.get_logger("rag.pipeline")


@dataclass
class PipelineConfig:
    """All tuneable knobs for the pipeline, collected in one place."""

    # Chunking
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_chunk_size: int = 100

    # Embedding store / ChromaDB
    chroma_persist_dir: str = "./data/chromadb"
    default_collection: str = "default"
    distance_metric: str = "cosine"

    # Retrieval
    top_k: int = 5
    rerank_strategy: RerankStrategy = RerankStrategy.RELEVANCE
    relevance_threshold: float = 0.0
    max_context_length: int = 4000

    # Gateway
    gateway_url: str = "http://localhost:8000"
    gateway_api_key: Optional[str] = None
    default_model: str = "gpt-4o-mini"
    gateway_timeout: float = 60.0

    # Ingestion
    allowed_formats: Optional[List[str]] = None
    max_file_size_mb: float = 50.0


@dataclass
class QueryResult:
    """Complete result of a RAG query (retrieval + generation)."""
    query: str
    answer: str
    sources: List[Dict[str, Any]]
    retrieval: RetrievalResponse
    model: str
    collection: str


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Typical usage::

        pipeline = RAGPipeline(config)
        pipeline.initialize()
        pipeline.ingest_text("Some long doc here", title="Design Doc")
        result = await pipeline.query("What is the architecture?")
        print(result.answer)
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self._ingester: Optional[DocumentIngester] = None
        self._chunker: Optional[ChunkingEngine] = None
        self._store: Optional[EmbeddingStore] = None
        self._retriever: Optional[RetrievalEngine] = None
        self._gateway: Optional[GatewayClient] = None
        self._initialized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Build all sub-components based on current config."""
        cfg = self.config

        self._ingester = DocumentIngester()

        self._chunker = ChunkingEngine(
            strategy=cfg.chunking_strategy,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_size=cfg.min_chunk_size,
        )

        self._store = EmbeddingStore(
            persist_directory=cfg.chroma_persist_dir,
            default_collection=cfg.default_collection,
            distance_metric=cfg.distance_metric,
        )

        self._retriever = RetrievalEngine(
            embedding_store=self._store,
            default_top_k=cfg.top_k,
            rerank_strategy=cfg.rerank_strategy,
            relevance_threshold=cfg.relevance_threshold,
            max_context_length=cfg.max_context_length,
        )

        self._gateway = GatewayClient(
            gateway_url=cfg.gateway_url,
            api_key=cfg.gateway_api_key,
            default_model=cfg.default_model,
            timeout=cfg.gateway_timeout,
        )

        self._initialized = True
        logger.info("RAG pipeline initialised", gateway=cfg.gateway_url, model=cfg.default_model)

    def shutdown(self) -> None:
        logger.info("RAG pipeline shut down")
        self._initialized = False

    @property
    def is_ready(self) -> bool:
        return self._initialized

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def store(self) -> EmbeddingStore:
        assert self._store is not None, "Pipeline not initialised"
        return self._store

    @property
    def gateway(self) -> GatewayClient:
        assert self._gateway is not None, "Pipeline not initialised"
        return self._gateway

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest_text(
        self,
        text: str,
        title: Optional[str] = None,
        source: str = "api",
        collection_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Ingest raw text → chunk → store."""
        assert self._initialized, "Pipeline not initialised"

        doc = self._ingester.ingest_text(text, title=title, source=source, tags=tags)
        chunks = self._chunker.chunk_document(doc)
        result = self._store.add_chunks(chunks, collection_name=collection_name)
        result["document_id"] = doc.id
        result["chunks"] = len(chunks)
        return result

    def ingest_file(
        self,
        file_path: str,
        collection_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        assert self._initialized, "Pipeline not initialised"

        doc = self._ingester.ingest_file(file_path, tags=tags)
        chunks = self._chunker.chunk_document(doc)
        result = self._store.add_chunks(chunks, collection_name=collection_name)
        result["document_id"] = doc.id
        result["chunks"] = len(chunks)
        return result

    def ingest_directory(
        self,
        dir_path: str,
        collection_name: Optional[str] = None,
        recursive: bool = True,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        assert self._initialized, "Pipeline not initialised"

        docs = self._ingester.ingest_directory(dir_path, recursive=recursive, tags=tags)
        all_chunks: List[TextChunk] = []
        for doc in docs:
            all_chunks.extend(self._chunker.chunk_document(doc))
        result = self._store.add_chunks(all_chunks, collection_name=collection_name)
        result["documents"] = len(docs)
        result["chunks"] = len(all_chunks)
        return result

    # ------------------------------------------------------------------
    # Query (retrieve + generate)
    # ------------------------------------------------------------------

    async def query(
        self,
        question: str,
        collection_name: Optional[str] = None,
        top_k: Optional[int] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> QueryResult:
        """Full RAG: retrieve context then call the LLM via the Gateway."""
        assert self._initialized, "Pipeline not initialised"

        retrieval = self._retriever.retrieve(
            query=question,
            collection_name=collection_name,
            top_k=top_k,
        )

        llm_model = model or self.config.default_model

        if retrieval.context:
            answer = await self._gateway.generate_answer(
                query=question,
                context=retrieval.context,
                system_prompt=system_prompt,
                model=llm_model,
            )
        else:
            answer = "No relevant context found in the knowledge base for your query."

        sources = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "relevance": round(r.relevance_score, 4),
                "preview": r.content[:200],
            }
            for r in retrieval.results
        ]

        return QueryResult(
            query=question,
            answer=answer,
            sources=sources,
            retrieval=retrieval,
            model=llm_model,
            collection=retrieval.collection,
        )

    # ------------------------------------------------------------------
    # Retrieve only (no LLM call)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        collection_name: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RetrievalResponse:
        """Vector search without LLM generation."""
        assert self._initialized, "Pipeline not initialised"
        return self._retriever.retrieve(query=query, collection_name=collection_name, top_k=top_k)

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def list_collections(self) -> List[Dict[str, Any]]:
        assert self._initialized, "Pipeline not initialised"
        return self._store.list_collections()

    def delete_collection(self, name: str) -> bool:
        assert self._initialized, "Pipeline not initialised"
        return self._store.delete_collection(name)

    def get_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "gateway_url": self.config.gateway_url,
            "default_model": self.config.default_model,
            "chunking_strategy": self.config.chunking_strategy.value,
            "default_collection": self.config.default_collection,
            "collections": self._store.list_collections() if self._initialized else [],
        }
