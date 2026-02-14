"""
ee-rag-system – FastAPI application entry point.

Initialises the RAG pipeline during lifespan and mounts all routers.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from rag_system.core.pipeline import RAGPipeline, PipelineConfig
from rag_system.core.chunking import ChunkingStrategy
from rag_system.core.retrieval import RerankStrategy
from rag_system.api.endpoints import router as rag_router, set_pipeline

logger = structlog.get_logger("rag.main")


def _build_config() -> PipelineConfig:
    """Build pipeline config from environment variables with sensible defaults."""
    return PipelineConfig(
        chunking_strategy=ChunkingStrategy(os.getenv("RAG_CHUNKING_STRATEGY", "recursive")),
        chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "200")),
        min_chunk_size=int(os.getenv("RAG_MIN_CHUNK_SIZE", "100")),
        chroma_persist_dir=os.getenv("RAG_CHROMA_DIR", "./data/chromadb"),
        default_collection=os.getenv("RAG_DEFAULT_COLLECTION", "default"),
        distance_metric=os.getenv("RAG_DISTANCE_METRIC", "cosine"),
        top_k=int(os.getenv("RAG_TOP_K", "5")),
        rerank_strategy=RerankStrategy(os.getenv("RAG_RERANK_STRATEGY", "relevance")),
        relevance_threshold=float(os.getenv("RAG_RELEVANCE_THRESHOLD", "0.0")),
        max_context_length=int(os.getenv("RAG_MAX_CONTEXT_LENGTH", "4000")),
        gateway_url=os.getenv("AI_GATEWAY_URL", "http://localhost:8000"),
        gateway_api_key=os.getenv("AI_GATEWAY_API_KEY"),
        default_model=os.getenv("RAG_DEFAULT_MODEL", "gpt-4o-mini"),
        gateway_timeout=float(os.getenv("AI_GATEWAY_TIMEOUT", "60.0")),
        max_file_size_mb=float(os.getenv("RAG_MAX_FILE_SIZE_MB", "50.0")),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start / stop the RAG pipeline."""
    config = _build_config()
    pipeline = RAGPipeline(config)
    pipeline.initialize()
    set_pipeline(pipeline)
    logger.info("RAG pipeline ready", gateway=config.gateway_url)
    yield
    pipeline.shutdown()
    logger.info("RAG pipeline shut down")


app = FastAPI(
    title="ee-rag-system",
    description="Enterprise RAG system – standalone service connected to AI Gateway",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount RAG routes
app.include_router(rag_router, prefix="/api/v1/rag", tags=["rag"])


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "ee-rag-system"}


@app.get("/")
async def root():
    return {
        "service": "ee-rag-system",
        "version": "0.1.0",
        "docs": "/docs",
        "rag_endpoints": "/api/v1/rag",
    }
