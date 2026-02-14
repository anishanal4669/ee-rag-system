"""
Retrieval Engine

Queries the EmbeddingStore and assembles context for LLM prompts,
with optional re-ranking strategies.
"""

from enum import Enum
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import structlog

from rag_system.core.embedding_store import EmbeddingStore

logger = structlog.get_logger("rag.retrieval")


class RerankStrategy(str, Enum):
    NONE = "none"
    RELEVANCE = "relevance"
    DIVERSITY = "diversity"


@dataclass
class RetrievalResult:
    """A single search result with relevance scoring."""
    chunk_id: str
    content: str
    document_id: str
    relevance_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResponse:
    """Full retrieval output (results + assembled context)."""
    query: str
    results: List[RetrievalResult]
    context: str
    total_results: int
    collection: str


class RetrievalEngine:
    """
    High-level retrieval & context assembly.

    Args:
        embedding_store: An initialised EmbeddingStore for vector search.
        default_top_k: Default number of results to return.
        rerank_strategy: Post-retrieval re-ranking approach.
        relevance_threshold: Minimum relevance score (0-1).
        max_context_length: Max character length for assembled context.
    """

    def __init__(
        self,
        embedding_store: EmbeddingStore,
        default_top_k: int = 5,
        rerank_strategy: RerankStrategy = RerankStrategy.RELEVANCE,
        relevance_threshold: float = 0.0,
        max_context_length: int = 4000,
    ):
        self.store = embedding_store
        self.default_top_k = default_top_k
        self.rerank_strategy = rerank_strategy
        self.relevance_threshold = relevance_threshold
        self.max_context_length = max_context_length

    def retrieve(
        self,
        query: str,
        collection_name: Optional[str] = None,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> RetrievalResponse:
        """Search the vector store and return ranked, context-assembled results."""
        k = top_k or self.default_top_k
        name = collection_name or self.store.default_collection

        raw_results = self.store.search(
            query=query,
            collection_name=name,
            n_results=k * 2,  # fetch extra for post-filtering
            where=where,
        )

        retrieval_results = self._to_retrieval_results(raw_results)
        retrieval_results = self._apply_threshold(retrieval_results)
        retrieval_results = self._rerank(retrieval_results, query)
        retrieval_results = retrieval_results[:k]

        context = self._assemble_context(retrieval_results)

        logger.info(
            "Retrieval complete",
            query_preview=query[:80],
            collection=name,
            results=len(retrieval_results),
        )

        return RetrievalResponse(
            query=query,
            results=retrieval_results,
            context=context,
            total_results=len(retrieval_results),
            collection=name,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_retrieval_results(raw: List[Dict[str, Any]]) -> List[RetrievalResult]:
        results: List[RetrievalResult] = []
        for item in raw:
            results.append(
                RetrievalResult(
                    chunk_id=item["id"],
                    content=item.get("content", ""),
                    document_id=item.get("metadata", {}).get("document_id", ""),
                    relevance_score=item.get("relevance_score", 0.0),
                    metadata=item.get("metadata", {}),
                )
            )
        return results

    def _apply_threshold(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        if self.relevance_threshold <= 0:
            return results
        return [r for r in results if r.relevance_score >= self.relevance_threshold]

    def _rerank(self, results: List[RetrievalResult], query: str) -> List[RetrievalResult]:
        if self.rerank_strategy == RerankStrategy.NONE:
            return results
        if self.rerank_strategy == RerankStrategy.RELEVANCE:
            return sorted(results, key=lambda r: r.relevance_score, reverse=True)
        if self.rerank_strategy == RerankStrategy.DIVERSITY:
            return self._diversity_rerank(results)
        return results

    @staticmethod
    def _diversity_rerank(results: List[RetrievalResult]) -> List[RetrievalResult]:
        """MMR-inspired: penalise results from the same document."""
        if not results:
            return results

        sorted_by_score = sorted(results, key=lambda r: r.relevance_score, reverse=True)
        selected: List[RetrievalResult] = [sorted_by_score[0]]
        seen_docs = {sorted_by_score[0].document_id}
        remaining = sorted_by_score[1:]

        while remaining:
            # Prefer results from unseen documents
            unseen = [r for r in remaining if r.document_id not in seen_docs]
            pick_from = unseen if unseen else remaining

            best = max(pick_from, key=lambda r: r.relevance_score)
            selected.append(best)
            seen_docs.add(best.document_id)
            remaining.remove(best)

        return selected

    def _assemble_context(self, results: List[RetrievalResult]) -> str:
        """Build a prompt-ready context string from results."""
        if not results:
            return ""

        parts: List[str] = []
        total_len = 0
        for idx, r in enumerate(results, 1):
            header = f"[Source {idx}]"
            if r.metadata.get("source"):
                header += f" ({r.metadata['source']})"
            section = f"{header}\n{r.content}\n"

            if total_len + len(section) > self.max_context_length:
                remaining = self.max_context_length - total_len
                if remaining > 50:
                    parts.append(section[:remaining] + "...")
                break

            parts.append(section)
            total_len += len(section)

        return "\n".join(parts)
