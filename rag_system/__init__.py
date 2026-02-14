"""
ee-rag-system — Enterprise RAG Pipeline

Standalone Retrieval-Augmented Generation service that connects
to the AI Gateway for LLM inference and embeddings.

Components:
    - DocumentIngester: Multi-format document loading
    - ChunkingEngine: Configurable text splitting strategies
    - EmbeddingStore: ChromaDB-backed vector storage
    - RetrievalService: Search, rerank, context assembly
    - GatewayClient: AI Gateway integration for LLM and embeddings
    - RAGPipeline: End-to-end orchestrator
"""
