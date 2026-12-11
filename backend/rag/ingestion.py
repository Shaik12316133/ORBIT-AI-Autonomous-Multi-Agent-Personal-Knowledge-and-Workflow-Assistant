"""Document extraction and preprocessing for PDF, TXT, and Markdown sources."""

import hashlib
import io
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.documents import Document
from pypdf import PdfReader

from backend.core.exceptions import DocumentIngestionError
from backend.core.logging import get_logger

logger = get_logger("rag_ingestion")

SupportedFileType = Literal["pdf", "txt", "md"]


def preprocess_text(raw_text: str) -> str:
    """Clean extracted text while preserving paragraph structure."""
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Join soft line-break hyphenations (e.g., "slow-\nhealing" -> "slow-healing")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1-\2", text)
    # Collapse runs of horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Strip trailing spaces per line
    text = "\n".join(line.strip() for line in text.split("\n"))
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def generate_doc_id(
    user_id: str,
    filename: str,
    explicit_doc_id: str | None = None,
) -> str:
    """Generate a deterministic, user-scoped document identifier."""
    if explicit_doc_id and explicit_doc_id.strip():
        return explicit_doc_id.strip()
    normalized = f"{user_id.strip()}::{Path(filename).name.strip().lower()}"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def _detect_file_type(filename: str) -> SupportedFileType:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".md":
        return "md"
    if suffix == ".txt":
        return "txt"
    raise DocumentIngestionError(
        f"Unsupported file extension '{suffix or '(none)'}'. Supported: .pdf, .txt, .md"
    )


class DocumentIngestor:
    """Extracts and preprocesses page-aware LangChain Documents from PDF and text inputs."""

    def load_from_file(
        self,
        file_path: str | Path,
        *,
        user_id: str,
        doc_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[Document], str, SupportedFileType, int, str]:
        """Read a local PDF/TXT/MD file into preprocessed Documents."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise DocumentIngestionError(f"File not found: {path}")
        raw_bytes = path.read_bytes()
        return self.load_from_bytes(
            filename=path.name,
            data=raw_bytes,
            user_id=user_id,
            source=str(path),
            doc_id=doc_id,
            extra_metadata=extra_metadata,
        )

    def load_from_bytes(
        self,
        *,
        filename: str,
        data: bytes,
        user_id: str,
        source: str | None = None,
        doc_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[Document], str, SupportedFileType, int, str]:
        """Extract preprocessed Documents from raw PDF or UTF-8 text bytes."""
        if not data:
            raise DocumentIngestionError(f"Uploaded file '{filename}' is empty.")

        file_type = _detect_file_type(filename)
        resolved_doc_id = generate_doc_id(user_id, filename, explicit_doc_id=doc_id)
        content_sha256 = hashlib.sha256(data).hexdigest()
        source_label = source or Path(filename).name
        base_meta = dict(extra_metadata or {})

        docs: list[Document] = []
        if file_type == "pdf":
            try:
                reader = PdfReader(io.BytesIO(data))
            except Exception as exc:
                raise DocumentIngestionError(
                    f"Failed to parse PDF '{filename}': {exc}"
                ) from exc

            page_count = max(1, len(reader.pages))
            for idx, page in enumerate(reader.pages):
                cleaned = preprocess_text(page.extract_text() or "")
                if not cleaned:
                    continue
                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            **base_meta,
                            "doc_id": resolved_doc_id,
                            "user_id": user_id,
                            "filename": Path(filename).name,
                            "file_type": file_type,
                            "source": source_label,
                            "page": idx + 1,
                        },
                    )
                )
        else:
            try:
                decoded = data.decode("utf-8")
            except UnicodeDecodeError:
                decoded = data.decode("latin-1", errors="replace")

            cleaned = preprocess_text(decoded)
            page_count = 1
            if cleaned:
                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            **base_meta,
                            "doc_id": resolved_doc_id,
                            "user_id": user_id,
                            "filename": Path(filename).name,
                            "file_type": file_type,
                            "source": source_label,
                            "page": 1,
                        },
                    )
                )

        if not docs:
            raise DocumentIngestionError(
                f"No extractable text found in '{filename}'."
            )

        logger.info(
            "Extracted %d non-empty page(s) from '%s' (doc_id=%s, type=%s)",
            len(docs),
            filename,
            resolved_doc_id,
            file_type,
        )
        return docs, resolved_doc_id, file_type, page_count, content_sha256

    def load_from_text(
        self,
        *,
        filename: str,
        content: str,
        user_id: str,
        doc_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[Document], str, SupportedFileType, int, str]:
        """Ingest raw text or markdown string into preprocessed Documents."""
        # Default to .txt if caller omits extension
        normalized_name = filename if Path(filename).suffix else f"{filename}.txt"
        return self.load_from_bytes(
            filename=normalized_name,
            data=content.encode("utf-8"),
            user_id=user_id,
            source=normalized_name,
            doc_id=doc_id,
            extra_metadata=extra_metadata,
        )
