"""Deterministic content-quality inspection tools for ContentAgent."""

import re
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from backend.tools.base import ToolExecutionTracker, build_validated_tool


class _AnalyzeDraftArgs(BaseModel):
    draft_text: str = Field(..., min_length=1, max_length=32000)
    min_words: int = Field(default=120, ge=20, le=5000)


def analyze_content_quality(draft_text: str, min_words: int = 120) -> dict[str, Any]:
    """Measure structural completeness, word count, headings, and citations of a draft."""
    words = re.findall(r"\b\w+\b", draft_text)
    word_count = len(words)
    headings = re.findall(r"^#{1,4}\s+.+$", draft_text, flags=re.MULTILINE)
    sentences = [s.strip() for s in re.split(r"[.!?]+", draft_text) if s.strip()]
    has_citations = bool(
        re.search(r"(\[Source\s+\d+\]|https?://\S+|\[\d+\])", draft_text)
    )

    issues: list[str] = []
    if word_count < min_words:
        issues.append(f"Word count ({word_count}) is below target ({min_words}).")
    if len(headings) == 0:
        issues.append("Draft lacks markdown section headings (# / ##).")
    if len(sentences) < 3:
        issues.append("Draft has fewer than 3 sentences.")

    return {
        "ok": True,
        "word_count": word_count,
        "heading_count": len(headings),
        "sentence_count": len(sentences),
        "has_citations": has_citations,
        "meets_structure_bar": len(issues) == 0,
        "issues": issues,
    }


def create_content_tools(
    *, tracker: ToolExecutionTracker | None = None
) -> list[StructuredTool]:
    """Build tools for ContentAgent to evaluate draft structure and quality."""
    return [
        build_validated_tool(
            name="analyze_content_quality",
            description=(
                "Analyze a written article or report draft for word count, markdown headings, "
                "sentence structure, and citation markers."
            ),
            args_schema=_AnalyzeDraftArgs,
            func=analyze_content_quality,
            tracker=tracker,
        )
    ]
