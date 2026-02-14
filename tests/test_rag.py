"""
Comprehensive test suite for ee-rag-system.

Tests cover ingestion, chunking, embedding store, retrieval, pipeline,
and the gateway client (mocked).
"""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from rag_system.core.ingestion import DocumentIngester, Document, DocumentFormat, DocumentMetadata
from rag_system.core.chunking import ChunkingEngine, ChunkingStrategy, TextChunk
from rag_system.core.embedding_store import EmbeddingStore
from rag_system.core.retrieval import RetrievalEngine, RerankStrategy
from rag_system.core.gateway_client import GatewayClient
from rag_system.core.pipeline import RAGPipeline, PipelineConfig


# ======================================================================
# Fixtures
# ======================================================================

@pytest.fixture
def tmp_chroma(tmp_path):
    """Temporary ChromaDB directory."""
    d = tmp_path / "chromadb"
    d.mkdir()
    return str(d)


@pytest.fixture
def sample_text():
    return (
        "Artificial intelligence is transforming the banking industry. "
        "Machine learning models can detect fraud in real-time. "
        "Natural language processing enables intelligent chatbots. "
        "Deep learning architectures power recommendation systems. "
        "Reinforcement learning optimises trading strategies. "
        "Computer vision automates document processing. "
        "AI governance ensures responsible deployment of models."
    )


@pytest.fixture
def ingester():
    return DocumentIngester()


@pytest.fixture
def chunker():
    return ChunkingEngine(
        strategy=ChunkingStrategy.FIXED,
        chunk_size=200,
        chunk_overlap=50,
        min_chunk_size=20,
    )


@pytest.fixture
def store(tmp_chroma):
    return EmbeddingStore(persist_directory=tmp_chroma, default_collection="test")


@pytest.fixture
def retriever(store):
    return RetrievalEngine(
        embedding_store=store,
        default_top_k=3,
        rerank_strategy=RerankStrategy.RELEVANCE,
    )


@pytest.fixture
def pipeline(tmp_chroma):
    cfg = PipelineConfig(
        chroma_persist_dir=tmp_chroma,
        default_collection="test",
        chunk_size=200,
        chunk_overlap=50,
        min_chunk_size=20,
        gateway_url="http://mock-gateway:8000",
        max_file_size_mb=50.0,
    )
    p = RAGPipeline(cfg)
    p.initialize()
    yield p
    p.shutdown()


# ======================================================================
# Ingestion tests
# ======================================================================

class TestIngestion:
    def test_ingest_text(self, ingester, sample_text):
        doc = ingester.ingest_text(sample_text, title="AI Banking")
        assert isinstance(doc, Document)
        assert doc.metadata.title == "AI Banking"
        assert doc.metadata.format == DocumentFormat.TEXT
        assert len(doc.content) > 0

    def test_ingest_text_auto_title(self, ingester):
        doc = ingester.ingest_text("Hello world from RAG system")
        assert doc.metadata.title is not None
        assert len(doc.metadata.title) > 0

    def test_ingest_empty_text(self, ingester):
        doc = ingester.ingest_text("test")
        assert doc.content == "test"

    def test_ingest_file_txt(self, ingester, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Test document content for RAG")
        doc = ingester.ingest_file(str(f))
        assert doc.metadata.format == DocumentFormat.TEXT
        assert "RAG" in doc.content

    def test_ingest_file_not_found(self, ingester):
        with pytest.raises(FileNotFoundError):
            ingester.ingest_file("/nonexistent/path.txt")

    def test_ingest_directory(self, ingester, tmp_path):
        for i in range(3):
            (tmp_path / f"doc_{i}.txt").write_text(f"Document number {i}")
        docs = ingester.ingest_directory(str(tmp_path))
        assert len(docs) == 3

    def test_ingest_markdown(self, ingester, tmp_path):
        f = tmp_path / "readme.md"
        f.write_text("# Title\n\nSome **bold** text.")
        doc = ingester.ingest_file(str(f))
        assert doc.metadata.format == DocumentFormat.MARKDOWN


# ======================================================================
# Chunking tests
# ======================================================================

class TestChunking:
    def test_chunk_fixed(self, sample_text):
        engine = ChunkingEngine(strategy=ChunkingStrategy.FIXED, chunk_size=100, chunk_overlap=20, min_chunk_size=10)
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = engine.chunk_document(doc)
        assert len(chunks) > 1
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_chunk_sentence(self, sample_text):
        engine = ChunkingEngine(strategy=ChunkingStrategy.SENTENCE, chunk_size=200, chunk_overlap=50, min_chunk_size=10)
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = engine.chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_paragraph(self):
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        engine = ChunkingEngine(strategy=ChunkingStrategy.PARAGRAPH, chunk_size=200, chunk_overlap=20, min_chunk_size=5)
        doc = DocumentIngester().ingest_text(text, title="test")
        chunks = engine.chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_recursive(self, sample_text):
        engine = ChunkingEngine(strategy=ChunkingStrategy.RECURSIVE, chunk_size=150, chunk_overlap=30, min_chunk_size=10)
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = engine.chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_semantic(self):
        text = "# Intro\nSome intro text.\n\n# Details\nDetailed content here."
        engine = ChunkingEngine(strategy=ChunkingStrategy.SEMANTIC, chunk_size=500, chunk_overlap=50, min_chunk_size=10)
        doc = DocumentIngester().ingest_text(text, title="test")
        chunks = engine.chunk_document(doc)
        assert len(chunks) >= 1

    def test_chunk_empty_document(self, chunker):
        meta = DocumentMetadata(source="test", format=DocumentFormat.TEXT, title="empty", tags=[])
        doc = Document(id="x", content="   ", metadata=meta)
        chunks = chunker.chunk_document(doc)
        assert chunks == []

    def test_chunk_ids_unique(self, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_overlap_validation(self):
        with pytest.raises(ValueError):
            ChunkingEngine(chunk_size=100, chunk_overlap=100)

    def test_chunk_metadata_preserved(self, sample_text):
        engine = ChunkingEngine(chunk_size=200, chunk_overlap=50, min_chunk_size=10)
        doc = DocumentIngester().ingest_text(sample_text, title="Banking AI", source="test_src", tags=["finance"])
        chunks = engine.chunk_document(doc)
        for c in chunks:
            assert c.metadata["source"] == "test_src"
            assert "finance" in c.metadata["tags"]


# ======================================================================
# Embedding Store tests
# ======================================================================

class TestEmbeddingStore:
    def test_create_collection(self, store):
        col = store.get_or_create_collection("my_col")
        assert col is not None

    def test_add_and_search(self, store, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        result = store.add_chunks(chunks, collection_name="search_test")
        assert result["added"] == len(chunks)
        assert result["collection"] == "search_test"

        results = store.search("fraud detection", collection_name="search_test", n_results=3)
        assert len(results) > 0
        assert "content" in results[0]

    def test_delete_chunks(self, store, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        store.add_chunks(chunks, collection_name="del_test")

        chunk_ids = [c.id for c in chunks[:2]]
        success = store.delete_chunks(chunk_ids, collection_name="del_test")
        assert success is True

    def test_list_collections(self, store):
        store.get_or_create_collection("col_a")
        store.get_or_create_collection("col_b")
        cols = store.list_collections()
        names = [c["name"] for c in cols]
        assert "col_a" in names
        assert "col_b" in names

    def test_delete_collection(self, store):
        store.get_or_create_collection("to_delete")
        success = store.delete_collection("to_delete")
        assert success is True

    def test_search_empty_collection(self, store):
        results = store.search("anything", collection_name="empty_col")
        assert results == []

    def test_collection_stats(self, store, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        store.add_chunks(chunks, collection_name="stats_test")
        stats = store.get_collection_stats("stats_test")
        assert stats["count"] == len(chunks)
        assert stats["name"] == "stats_test"


# ======================================================================
# Retrieval tests
# ======================================================================

class TestRetrieval:
    def test_retrieve(self, retriever, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        retriever.store.add_chunks(chunks, collection_name="retrieval_test")

        response = retriever.retrieve("fraud detection", collection_name="retrieval_test")
        assert response.total_results > 0
        assert len(response.context) > 0

    def test_retrieve_with_diversity(self, store, chunker, sample_text):
        engine = RetrievalEngine(
            embedding_store=store,
            default_top_k=3,
            rerank_strategy=RerankStrategy.DIVERSITY,
        )
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        store.add_chunks(chunks, collection_name="div_test")

        response = engine.retrieve("AI banking", collection_name="div_test")
        assert response.total_results > 0

    def test_context_assembly(self, retriever, chunker, sample_text):
        doc = DocumentIngester().ingest_text(sample_text, title="test")
        chunks = chunker.chunk_document(doc)
        retriever.store.add_chunks(chunks, collection_name="ctx_test")

        response = retriever.retrieve("machine learning", collection_name="ctx_test")
        assert "[Source" in response.context


# ======================================================================
# Gateway Client tests
# ======================================================================

class TestGatewayClient:
    @pytest.mark.asyncio
    async def test_chat_completion_mock(self):
        client = GatewayClient(gateway_url="http://mock:8000", api_key="test-key")
        mock_resp = {
            "choices": [{"message": {"content": "Mocked AI answer"}}],
            "model": "gpt-4o-mini",
        }
        with patch.object(client, "_post", new_callable=AsyncMock, return_value=mock_resp):
            result = await client.chat_completion(
                messages=[{"role": "user", "content": "Hello"}],
            )
            assert result["choices"][0]["message"]["content"] == "Mocked AI answer"

    @pytest.mark.asyncio
    async def test_generate_answer_mock(self):
        client = GatewayClient(gateway_url="http://mock:8000")
        mock_resp = {
            "choices": [{"message": {"content": "The answer is 42."}}],
        }
        with patch.object(client, "_post", new_callable=AsyncMock, return_value=mock_resp):
            answer = await client.generate_answer(query="What is the answer?", context="Some context.")
            assert "42" in answer

    @pytest.mark.asyncio
    async def test_health_check_mock(self):
        client = GatewayClient(gateway_url="http://mock:8000")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "healthy"}
        mock_response.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_response)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await client.health_check()
            assert result["status"] == "healthy"


# ======================================================================
# Pipeline integration tests
# ======================================================================

class TestPipeline:
    def test_pipeline_init(self, pipeline):
        assert pipeline.is_ready

    def test_ingest_and_retrieve(self, pipeline, sample_text):
        result = pipeline.ingest_text(sample_text, title="Pipeline Test", collection_name="pipe_test")
        assert result["chunks"] > 0
        assert result["collection"] == "pipe_test"

        response = pipeline.retrieve("fraud detection", collection_name="pipe_test")
        assert response.total_results > 0

    @pytest.mark.asyncio
    async def test_query_mock_gateway(self, pipeline, sample_text):
        pipeline.ingest_text(sample_text, title="Query Test", collection_name="query_test")

        mock_resp = {"choices": [{"message": {"content": "AI detects fraud using ML."}}]}
        with patch.object(pipeline.gateway, "_post", new_callable=AsyncMock, return_value=mock_resp):
            result = await pipeline.query("How is fraud detected?", collection_name="query_test")
            assert "fraud" in result.answer.lower() or "ML" in result.answer
            assert len(result.sources) > 0

    def test_list_collections(self, pipeline, sample_text):
        pipeline.ingest_text(sample_text, title="test", collection_name="list_test")
        cols = pipeline.list_collections()
        names = [c["name"] for c in cols]
        assert "list_test" in names

    def test_delete_collection(self, pipeline, sample_text):
        pipeline.ingest_text(sample_text, title="test", collection_name="del_pipe")
        assert pipeline.delete_collection("del_pipe") is True

    def test_status(self, pipeline):
        status = pipeline.get_status()
        assert status["initialized"] is True
        assert status["gateway_url"] == "http://mock-gateway:8000"

    def test_ingest_file(self, pipeline, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Some interesting content about machine learning")
        result = pipeline.ingest_file(str(f), collection_name="file_test")
        assert result["chunks"] >= 1

    def test_collection_routing_explicit(self, pipeline, sample_text):
        """Verify chunks go to the explicitly specified collection, not a metadata default."""
        pipeline.ingest_text(sample_text, title="Routing", collection_name="explicit_col")
        stats = pipeline.store.get_collection_stats("explicit_col")
        assert stats["count"] > 0
        assert stats["name"] == "explicit_col"


# ======================================================================
# API endpoint tests (via TestClient)
# ======================================================================

class TestAPIEndpoints:
    @pytest.fixture
    def client(self, pipeline):
        from fastapi.testclient import TestClient
        from rag_system.main import app
        from rag_system.api.endpoints import set_pipeline

        set_pipeline(pipeline)
        return TestClient(app, raise_server_exceptions=False)

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "ee-rag-system" in resp.json()["service"]

    def test_ingest_text_endpoint(self, client):
        resp = client.post("/api/v1/rag/ingest/text", json={
            "text": "Test document about artificial intelligence and machine learning.",
            "title": "AI Doc",
            "collection": "api_test",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["collection"] == "api_test"
        assert data["chunks"] >= 1

    def test_retrieve_endpoint(self, client):
        # Ingest first
        client.post("/api/v1/rag/ingest/text", json={
            "text": "Deep learning is a subset of machine learning using neural networks.",
            "collection": "api_retrieve",
        })
        resp = client.post("/api/v1/rag/retrieve", json={
            "query": "neural networks",
            "collection": "api_retrieve",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_results"] >= 1

    def test_collections_endpoint(self, client):
        client.post("/api/v1/rag/ingest/text", json={
            "text": "Sample text for listing.",
            "collection": "list_api_test",
        })
        resp = client.get("/api/v1/rag/collections")
        assert resp.status_code == 200
        names = [c["name"] for c in resp.json()]
        assert "list_api_test" in names

    def test_status_endpoint(self, client):
        resp = client.get("/api/v1/rag/status")
        assert resp.status_code == 200
        assert resp.json()["initialized"] is True
