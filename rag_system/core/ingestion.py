"""
Document Ingestion Module

Loads documents from multiple formats and sources:
    - Plain text (.txt)
    - Markdown (.md)
    - PDF (.pdf) — requires PyPDF2
    - Word documents (.docx) — requires python-docx
    - HTML (.html, .htm) — requires beautifulsoup4
    - JSON (.json)
    - CSV (.csv)
    - Directory-based batch ingestion
"""

import os
import hashlib
import mimetypes
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger("rag.ingestion")


class DocumentFormat(str, Enum):
    """Supported document formats."""
    TEXT = "text"
    MARKDOWN = "markdown"
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    JSON = "json"
    CSV = "csv"


@dataclass
class DocumentMetadata:
    """Metadata attached to an ingested document."""
    source: str
    format: DocumentFormat
    title: Optional[str] = None
    author: Optional[str] = None
    created_at: Optional[str] = None
    ingested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    file_size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    tags: List[str] = field(default_factory=list)
    custom: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """A loaded document ready for chunking."""
    id: str
    content: str
    metadata: DocumentMetadata

    @staticmethod
    def generate_id(source: str, content: str) -> str:
        """Deterministic document ID from source + content hash."""
        blob = f"{source}::{hashlib.sha256(content.encode('utf-8')).hexdigest()}"
        return hashlib.md5(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Format-specific loaders
# ---------------------------------------------------------------------------

def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_pdf(path: Path) -> str:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError("PyPDF2 required for PDF ingestion: pip install PyPDF2")
    reader = PdfReader(str(path))
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    try:
        import docx
    except ImportError:
        raise ImportError("python-docx required for DOCX ingestion: pip install python-docx")
    doc = docx.Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _load_html(path: Path) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("beautifulsoup4 required for HTML ingestion: pip install beautifulsoup4")
    raw = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def _load_json(path: Path) -> str:
    import json as _json
    data = _json.loads(path.read_text(encoding="utf-8"))

    def _flatten(obj: Any, prefix: str = "") -> List[str]:
        lines: List[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                lines.extend(_flatten(v, f"{prefix}{k}: "))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                lines.extend(_flatten(v, f"{prefix}[{i}] "))
        else:
            lines.append(f"{prefix}{obj}")
        return lines

    return "\n".join(_flatten(data))


def _load_csv(path: Path) -> str:
    import csv
    rows: List[str] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader, None)
        if headers:
            for row in reader:
                parts = [f"{h}: {v}" for h, v in zip(headers, row)]
                rows.append(" | ".join(parts))
    return "\n".join(rows)


_LOADERS = {
    DocumentFormat.TEXT: _load_text,
    DocumentFormat.MARKDOWN: _load_markdown,
    DocumentFormat.PDF: _load_pdf,
    DocumentFormat.DOCX: _load_docx,
    DocumentFormat.HTML: _load_html,
    DocumentFormat.JSON: _load_json,
    DocumentFormat.CSV: _load_csv,
}

_EXT_MAP: Dict[str, DocumentFormat] = {
    ".txt": DocumentFormat.TEXT,
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
    ".json": DocumentFormat.JSON,
    ".csv": DocumentFormat.CSV,
}


class DocumentIngester:
    """
    Multi-format document ingestion engine.

    Loads documents from files or raw text, attaches metadata,
    and returns ``Document`` objects ready for the chunking stage.
    """

    def ingest_file(
        self,
        path: str,
        *,
        tags: Optional[List[str]] = None,
        metadata_overrides: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """Ingest a single file from disk."""
        file_path = Path(path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        fmt = self._detect_format(file_path)
        loader = _LOADERS.get(fmt)
        if loader is None:
            raise ValueError(f"Unsupported format: {fmt}")

        content = loader(file_path)
        if not content.strip():
            logger.warning("Empty content extracted", path=str(file_path))

        stat = file_path.stat()
        meta = DocumentMetadata(
            source=str(file_path),
            format=fmt,
            title=file_path.stem,
            file_size_bytes=stat.st_size,
            tags=tags or [],
            custom=metadata_overrides or {},
        )

        doc_id = Document.generate_id(str(file_path), content)
        doc = Document(id=doc_id, content=content, metadata=meta)
        logger.info("Document ingested", doc_id=doc_id, source=str(file_path),
                     format=fmt.value, content_length=len(content))
        return doc

    def ingest_text(
        self,
        text: str,
        *,
        source: str = "inline",
        title: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata_overrides: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """Ingest raw text directly."""
        meta = DocumentMetadata(
            source=source,
            format=DocumentFormat.TEXT,
            title=title or source,
            tags=tags or [],
            custom=metadata_overrides or {},
        )
        doc_id = Document.generate_id(source, text)
        doc = Document(id=doc_id, content=text, metadata=meta)
        logger.info("Text ingested", doc_id=doc_id, source=source, content_length=len(text))
        return doc

    def ingest_directory(
        self,
        directory: str,
        *,
        recursive: bool = True,
        extensions: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> List[Document]:
        """Ingest all supported files from a directory."""
        dir_path = Path(directory).resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {dir_path}")

        pattern = "**/*" if recursive else "*"
        docs: List[Document] = []
        for file_path in sorted(dir_path.glob(pattern)):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if extensions and ext not in extensions:
                continue
            if ext not in _EXT_MAP:
                continue
            try:
                doc = self.ingest_file(str(file_path), tags=tags)
                docs.append(doc)
            except Exception as exc:
                logger.warning("Skipping file", path=str(file_path), error=str(exc))
        logger.info("Directory ingestion complete", directory=str(dir_path), total_files=len(docs))
        return docs

    @staticmethod
    def _detect_format(path: Path) -> DocumentFormat:
        ext = path.suffix.lower()
        fmt = _EXT_MAP.get(ext)
        if fmt:
            return fmt
        mime, _ = mimetypes.guess_type(str(path))
        if mime:
            if "pdf" in mime:
                return DocumentFormat.PDF
            if "html" in mime:
                return DocumentFormat.HTML
            if "json" in mime:
                return DocumentFormat.JSON
            if "csv" in mime:
                return DocumentFormat.CSV
        return DocumentFormat.TEXT
