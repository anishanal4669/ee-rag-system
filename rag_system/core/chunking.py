"""
Text Chunking Engine

Splits documents into overlapping chunks for embedding.
Strategies:
    - FIXED: Fixed-size character windows with overlap
    - SENTENCE: Sentence-boundary aware splitting
    - PARAGRAPH: Paragraph-boundary aware splitting
    - RECURSIVE: Hierarchical (paragraph → sentence → char)
    - SEMANTIC: Heading/section aware (Markdown/HTML)
"""

import re
import hashlib
from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

import structlog

from rag_system.core.ingestion import Document

logger = structlog.get_logger("rag.chunking")


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


@dataclass
class TextChunk:
    """A single chunk produced by the chunking engine."""
    id: str
    document_id: str
    content: str
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        """Rough token count (~4 chars/token for English)."""
        return max(1, len(self.content) // 4)


class ChunkingEngine:
    """
    Configurable text chunking engine.

    Args:
        strategy: Chunking strategy.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.
        min_chunk_size: Merge chunks smaller than this.
    """

    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        self._strategy_map = {
            ChunkingStrategy.FIXED: self._chunk_fixed,
            ChunkingStrategy.SENTENCE: self._chunk_sentence,
            ChunkingStrategy.PARAGRAPH: self._chunk_paragraph,
            ChunkingStrategy.RECURSIVE: self._chunk_recursive,
            ChunkingStrategy.SEMANTIC: self._chunk_semantic,
        }

    def chunk_document(self, document: Document) -> List[TextChunk]:
        """Split a Document into TextChunk objects."""
        text = document.content
        if not text.strip():
            logger.warning("Empty document, no chunks produced", doc_id=document.id)
            return []

        splitter = self._strategy_map.get(self.strategy, self._chunk_recursive)
        raw_chunks = splitter(text)
        raw_chunks = self._merge_small_chunks(raw_chunks)

        chunks: List[TextChunk] = []
        running_offset = 0
        for idx, chunk_text in enumerate(raw_chunks):
            start = text.find(chunk_text, running_offset)
            if start == -1:
                start = running_offset
            end = start + len(chunk_text)
            running_offset = max(running_offset, start + 1)

            chunk_id = self._generate_chunk_id(document.id, idx, chunk_text)
            chunk = TextChunk(
                id=chunk_id,
                document_id=document.id,
                content=chunk_text,
                chunk_index=idx,
                total_chunks=0,
                start_char=start,
                end_char=end,
                metadata={
                    "source": document.metadata.source,
                    "format": document.metadata.format.value,
                    "tags": document.metadata.tags,
                    "title": document.metadata.title,
                    "strategy": self.strategy.value,
                },
            )
            chunks.append(chunk)

        for c in chunks:
            c.total_chunks = len(chunks)

        logger.info("Document chunked", doc_id=document.id, strategy=self.strategy.value,
                     num_chunks=len(chunks),
                     avg_chunk_size=int(sum(len(c.content) for c in chunks) / max(len(chunks), 1)))
        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[TextChunk]:
        all_chunks: List[TextChunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _chunk_fixed(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def _chunk_sentence(self, text: str) -> List[str]:
        sentences = self._split_sentences(text)
        return self._group_segments(sentences)

    def _chunk_paragraph(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return self._group_segments(paragraphs)

    def _chunk_recursive(self, text: str) -> List[str]:
        separators = ["\n\n", "\n", ". ", " "]
        return self._recursive_split(text, separators)

    def _chunk_semantic(self, text: str) -> List[str]:
        heading_pattern = r"(?m)^(#{1,4}\s+.+)$"
        parts = re.split(heading_pattern, text)

        sections: List[str] = []
        current = ""
        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue
            if re.match(r"^#{1,4}\s+", part_stripped):
                if current.strip():
                    sections.append(current.strip())
                current = part_stripped + "\n"
            else:
                current += part_stripped + "\n"
        if current.strip():
            sections.append(current.strip())

        final: List[str] = []
        for section in sections:
            if len(section) <= self.chunk_size:
                final.append(section)
            else:
                final.extend(self._recursive_split(section, ["\n", ". ", " "]))
        return final

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        if not separators:
            return self._chunk_fixed(text)

        sep = separators[0]
        segments = text.split(sep)
        chunks: List[str] = []
        current = ""

        for segment in segments:
            candidate = (current + sep + segment).strip() if current else segment.strip()
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                if len(segment) > self.chunk_size:
                    chunks.extend(self._recursive_split(segment, separators[1:]))
                    current = ""
                else:
                    current = segment.strip()
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def _group_segments(self, segments: List[str]) -> List[str]:
        chunks: List[str] = []
        current = ""
        for segment in segments:
            candidate = current + ("\n" if current else "") + segment
            if len(candidate) > self.chunk_size and current:
                chunks.append(current.strip())
                overlap_text = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap_text + ("\n" if overlap_text else "") + segment
            else:
                current = candidate
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def _merge_small_chunks(self, chunks: List[str]) -> List[str]:
        if not chunks:
            return chunks
        merged: List[str] = []
        buffer = ""
        for chunk in chunks:
            if buffer:
                candidate = buffer + "\n" + chunk
                if len(candidate) <= self.chunk_size:
                    buffer = candidate
                else:
                    merged.append(buffer.strip())
                    buffer = chunk
            elif len(chunk) < self.min_chunk_size:
                buffer = chunk
            else:
                merged.append(chunk)
        if buffer.strip():
            if merged:
                candidate = merged[-1] + "\n" + buffer
                if len(candidate) <= self.chunk_size:
                    merged[-1] = candidate.strip()
                else:
                    merged.append(buffer.strip())
            else:
                merged.append(buffer.strip())
        return merged

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        pattern = r"(?<=[.!?])\s+(?=[A-Z])"
        raw = re.split(pattern, text)
        return [s.strip() for s in raw if s.strip()]

    @staticmethod
    def _generate_chunk_id(doc_id: str, index: int, content: str) -> str:
        blob = f"{doc_id}::{index}::{hashlib.sha256(content.encode()).hexdigest()[:16]}"
        return hashlib.md5(blob.encode()).hexdigest()
