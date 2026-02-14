# ee-rag-system

Enterprise Retrieval-Augmented Generation (RAG) system — a standalone FastAPI service that ingests documents, stores vector embeddings in ChromaDB, and generates LLM-powered answers via the **[AI Gateway](https://github.com/anishanal4669/ee-ai-gateway)** (`ee-ai-gateway`).

## Related Projects

- **[ee-ai-gateway](https://github.com/anishanal4669/ee-ai-gateway)** - Enterprise AI Gateway for LLM routing, load balancing, and unified API access
- **[ee-ai-registry](https://github.com/anishanal4669/ee-ai-registry)** - Centralized Prompt Registry and Model Registry for managing AI artifacts

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    ee-rag-system                         │
│                                                          │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────────┐  │
│  │ Document │→ │ Chunking │→ │    ChromaDB            │  │
│  │ Ingestion│  │ Engine   │  │  (Embedding Store)     │  │
│  └──────────┘  └──────────┘  └─────────┬──────────────┘  │
│                                         │                │
│  ┌──────────┐  ┌──────────────────┐     │                │
│  │ FastAPI  │→ │ Retrieval Engine │─────┘                │
│  │ Endpoints│  └────────┬─────────┘                      │
│  └──────────┘           │                                │
│                         ▼                                │
│              ┌──────────────────┐                        │
│              │  Gateway Client  │───────┐                │
│              └──────────────────┘       │                │
└─────────────────────────────────────────┼────────────────┘
                                          │ HTTP
                                          ▼
                               ┌───────────────────────┐
                               │   ee-ai-gateway       │
                               │  (LLM + Embedding     │
                               │     Proxy)            │
                               └──────────┬────────────┘
                                          │ (Optional)
                                          ▼
                               ┌───────────────────────┐
                               │   ee-ai-registry      | 
                               │  (Prompt & Model      │
                               │     Registry)         │
                               └───────────────────────┘
```

## Quick Start

```bash
# 1. Clone & enter the project
cd ee-rag-system

# 2. Create virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -e .

# 4. Configure
cp .env.example .env
# Edit .env — set AI_GATEWAY_URL and AI_GATEWAY_API_KEY

# 5. Start the server
uvicorn rag_system.main:app --host 0.0.0.0 --port 8001 --reload

# 6. Open docs
open http://localhost:8001/docs
```

## Connecting to AI Gateway

The RAG system connects to **[ee-ai-gateway](https://github.com/anishanal4669/ee-ai-gateway)** for:

| Capability | Gateway Endpoint | Purpose |
|---|---|---|
| Chat completions | `POST /api/v1/chat/completions` | Generate answers from retrieved context |
| Embeddings (optional) | `POST /api/v1/embeddings` | Proxy embedding requests through the gateway |
| Health check | `GET /health` | Verify gateway availability |

### AI Registry Integration

The AI Gateway can optionally integrate with **[ee-ai-registry](https://github.com/anishanal4669/ee-ai-registry)** to leverage:

- **Prompt Registry**: Version-controlled prompt templates with A/B testing capabilities
- **Model Registry**: Centralized model configuration, metadata, and lifecycle management
- **Dynamic Routing**: Intelligent model selection based on registry configurations

When using the registry, the RAG system benefits from:
- Centralized prompt management across environments
- Model versioning and rollback capabilities
- Cost optimization through intelligent routing
- Performance tracking and analytics

Configure via environment variables:

```bash
AI_GATEWAY_URL=http://localhost:8000   # Gateway base URL
AI_GATEWAY_API_KEY=your-api-key        # JWT or API key
AI_GATEWAY_TIMEOUT=60.0                # Request timeout (seconds)
RAG_DEFAULT_MODEL=gpt-4o-mini          # Default LLM model
```

## API Endpoints

All RAG endpoints are under `/api/v1/rag`:

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/rag/ingest/text` | Ingest raw text |
| `POST` | `/api/v1/rag/ingest/file` | Upload & ingest a file |
| `POST` | `/api/v1/rag/query` | Full RAG: retrieve + generate |
| `POST` | `/api/v1/rag/retrieve` | Retrieve context (no LLM call) |
| `GET` | `/api/v1/rag/collections` | List all collections |
| `DELETE` | `/api/v1/rag/collections/{name}` | Delete a collection |
| `GET` | `/api/v1/rag/status` | Pipeline status |
| `GET` | `/health` | Health check |

### Example: Ingest & Query

```bash
# Ingest a document
curl -X POST http://localhost:8001/api/v1/rag/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Transformers use self-attention to process sequences in parallel...",
    "title": "ML Basics",
    "collection": "technical"
  }'

# Ask a question (retrieves context + calls LLM via gateway)
curl -X POST http://localhost:8001/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do transformers process sequences?",
    "collection": "technical",
    "top_k": 5
  }'
```

## Project Structure

```
ee-rag-system/
├── rag_system/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app + lifespan
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints.py        # REST endpoints
│   └── core/
│       ├── __init__.py
│       ├── ingestion.py        # Multi-format document loader
│       ├── chunking.py         # 5 chunking strategies
│       ├── embedding_store.py  # ChromaDB vector store
│       ├── retrieval.py        # Search + re-ranking
│       ├── gateway_client.py   # AI Gateway HTTP client
│       └── pipeline.py         # End-to-end orchestrator
├── config/
│   └── rag.yaml                # Reference config
├── tests/
│   └── test_rag.py             # 43 tests
├── data/
│   └── chromadb/               # Persistent vector storage
├── pyproject.toml
├── .env.example
└── README.md
```

## Core Modules

### Document Ingestion (`ingestion.py`)
Supports: `.txt`, `.md`, `.pdf`, `.docx`, `.html`, `.json`, `.csv`

### Chunking Engine (`chunking.py`)
5 strategies: `fixed`, `sentence`, `paragraph`, `recursive` (default), `semantic`

### Embedding Store (`embedding_store.py`)
ChromaDB-backed vector store with collection management, batch operations, and optional gateway-proxied embeddings.

### Retrieval Engine (`retrieval.py`)
Semantic search with 3 re-ranking strategies: `none`, `relevance` (default), `diversity` (MMR-inspired).

### Gateway Client (`gateway_client.py`)
Async HTTP client for the AI Gateway with retry logic, auth, and convenience methods for chat completion and embedding generation.

### RAG Pipeline (`pipeline.py`)
Orchestrates the full flow: Ingest → Chunk → Embed → Retrieve → Generate.

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ --cov=rag_system --cov-report=term-missing
```

## Configuration

All settings can be configured via environment variables. See [.env.example](.env.example) for the full list.

| Variable | Default | Description |
|---|---|---|
| `AI_GATEWAY_URL` | `http://localhost:8000` | AI Gateway base URL |
| `AI_GATEWAY_API_KEY` | — | Auth token |
| `RAG_CHUNKING_STRATEGY` | `recursive` | Chunking strategy |
| `RAG_CHUNK_SIZE` | `1000` | Target chunk size (chars) |
| `RAG_CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RAG_CHROMA_DIR` | `./data/chromadb` | ChromaDB persistence path |
| `RAG_DEFAULT_COLLECTION` | `default` | Default collection name |
| `RAG_DISTANCE_METRIC` | `cosine` | Distance metric (cosine/l2/ip) |
| `RAG_TOP_K` | `5` | Default results to return |
| `RAG_RERANK_STRATEGY` | `relevance` | Re-ranking strategy |
| `RAG_DEFAULT_MODEL` | `gpt-4o-mini` | Default LLM model |

## License

MIT
