"""
FastAPI REST endpoints for the RAG system.

All routes are mounted under ``/api/v1/rag`` in main.py.
"""

from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends
from pydantic import BaseModel, Field

import structlog

logger = structlog.get_logger("rag.api")

router = APIRouter()


# ------------------------------------------------------------------
# Pydantic request / response models
# ------------------------------------------------------------------

class TextIngestRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to ingest")
    title: Optional[str] = None
    source: str = "api"
    collection: Optional[str] = None
    tags: Optional[List[str]] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language question")
    collection: Optional[str] = None
    top_k: int = Field(5, ge=1, le=50)
    model: Optional[str] = None
    system_prompt: Optional[str] = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection: Optional[str] = None
    top_k: int = Field(5, ge=1, le=50)


class IngestResponse(BaseModel):
    document_id: str
    chunks: int
    collection: str
    total: int


class QueryResponse(BaseModel):
    query: str
    answer: str
    model: str
    collection: str
    sources: List[dict]
    total_results: int


class RetrieveResponse(BaseModel):
    query: str
    collection: str
    total_results: int
    results: List[dict]
    context: str


class CollectionInfo(BaseModel):
    name: str
    count: int


class StatusResponse(BaseModel):
    initialized: bool
    gateway_url: str
    default_model: str
    chunking_strategy: str
    default_collection: str
    collections: List[dict]


# ------------------------------------------------------------------
# Dependency: pipeline instance (set during lifespan)
# ------------------------------------------------------------------

_pipeline = None


def set_pipeline(pipeline):
    """Called from main.py lifespan to inject the pipeline singleton."""
    global _pipeline
    _pipeline = pipeline


def get_pipeline():
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialised")
    return _pipeline


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@router.post("/ingest/text", response_model=IngestResponse, summary="Ingest raw text")
async def ingest_text(req: TextIngestRequest, pipeline=Depends(get_pipeline)):
    try:
        result = pipeline.ingest_text(
            text=req.text,
            title=req.title,
            source=req.source,
            collection_name=req.collection,
            tags=req.tags,
        )
        return IngestResponse(
            document_id=result["document_id"],
            chunks=result["chunks"],
            collection=result["collection"],
            total=result["total"],
        )
    except Exception as exc:
        logger.error("Ingest text failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/ingest/file", response_model=IngestResponse, summary="Ingest an uploaded file")
async def ingest_file(
    file: UploadFile = File(...),
    collection: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    pipeline=Depends(get_pipeline),
):
    import tempfile, shutil

    suffix = Path(file.filename or "upload.txt").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        tag_list = [t.strip() for t in tags.split(",")] if tags else None
        result = pipeline.ingest_file(tmp_path, collection_name=collection, tags=tag_list)
        return IngestResponse(
            document_id=result["document_id"],
            chunks=result["chunks"],
            collection=result["collection"],
            total=result["total"],
        )
    except Exception as exc:
        logger.error("Ingest file failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/query", response_model=QueryResponse, summary="RAG query (retrieve + generate)")
async def rag_query(req: QueryRequest, pipeline=Depends(get_pipeline)):
    try:
        result = await pipeline.query(
            question=req.query,
            collection_name=req.collection,
            top_k=req.top_k,
            model=req.model,
            system_prompt=req.system_prompt,
        )
        return QueryResponse(
            query=result.query,
            answer=result.answer,
            model=result.model,
            collection=result.collection,
            sources=result.sources,
            total_results=len(result.sources),
        )
    except Exception as exc:
        logger.error("RAG query failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/retrieve", response_model=RetrieveResponse, summary="Retrieve context (no LLM)")
async def retrieve(req: RetrieveRequest, pipeline=Depends(get_pipeline)):
    try:
        resp = pipeline.retrieve(
            query=req.query,
            collection_name=req.collection,
            top_k=req.top_k,
        )
        results = [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "document_id": r.document_id,
                "relevance_score": round(r.relevance_score, 4),
                "metadata": r.metadata,
            }
            for r in resp.results
        ]
        return RetrieveResponse(
            query=resp.query,
            collection=resp.collection,
            total_results=resp.total_results,
            results=results,
            context=resp.context,
        )
    except Exception as exc:
        logger.error("Retrieve failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/collections", response_model=List[CollectionInfo], summary="List all collections")
async def list_collections(pipeline=Depends(get_pipeline)):
    return pipeline.list_collections()


@router.delete("/collections/{name}", summary="Delete a collection")
async def delete_collection(name: str, pipeline=Depends(get_pipeline)):
    success = pipeline.delete_collection(name)
    if not success:
        raise HTTPException(status_code=404, detail=f"Collection '{name}' not found")
    return {"deleted": name}


@router.get("/status", response_model=StatusResponse, summary="Pipeline status")
async def status(pipeline=Depends(get_pipeline)):
    return pipeline.get_status()
