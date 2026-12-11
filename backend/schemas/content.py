"""Pydantic schemas for Phase 9 autonomous Article Writing & Revision workflow."""

from typing import Literal

from pydantic import BaseModel, Field


class ContentReviewResult(BaseModel):
    """Structured rubric evaluation produced by the Reviewer node."""

    score: int = Field(..., ge=1, le=10, description="Overall article quality score (1-10).")
    approved: bool = Field(
        ...,
        description="True only if score meets approval threshold and article is accurate, structured, and well-cited.",
    )
    feedback: str = Field(..., min_length=1, description="Actionable editorial feedback.")
    missing_information: list[str] = Field(
        default_factory=list,
        description="Specific gaps, weak explanations, or missing evidence/citations to add.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Concrete strengths observed in the current draft.",
    )


class RevisionHistoryEntry(BaseModel):
    """Audit record captured for each writer/reviewer/revision cycle."""

    iteration: int = Field(..., ge=0)
    stage: Literal["initial_draft", "revision"]
    score: int = Field(..., ge=1, le=10)
    approved: bool
    feedback: str
    missing_information: list[str] = Field(default_factory=list)
    word_count: int = Field(default=0, ge=0)
    heading_count: int = Field(default=0, ge=0)
    has_citations: bool = False
    model_used: str = ""


class ArticleWorkflowRequest(BaseModel):
    """Request contract for the autonomous LangGraph Research-Write-Review-Revise graph."""

    user_id: str = Field(default="default_user", min_length=1, max_length=128)
    topic: str = Field(..., min_length=3, max_length=2000)
    instructions: str | None = Field(default=None, max_length=4000)
    target_audience: str = Field(
        default="technical engineers and AI practitioners",
        min_length=2,
        max_length=300,
    )
    min_words: int = Field(default=250, ge=80, le=5000)
    approval_threshold: int = Field(default=8, ge=1, le=10)
    max_revisions: int = Field(default=2, ge=0, le=5)
    include_web_research: bool = True
    provided_sources: list[str] = Field(default_factory=list)
    provided_notes: list[str] = Field(default_factory=list)


class ArticleWorkflowResponse(BaseModel):
    """Final verified response returned by the Article Writing & Revision workflow."""

    topic: str
    status: Literal["approved", "max_revisions_reached", "failed"]
    final_article: str
    score: int = Field(..., ge=1, le=10)
    approved: bool
    revision_count: int = Field(default=0, ge=0)
    feedback: str = ""
    sources: list[str] = Field(default_factory=list)
    research_findings: list[str] = Field(default_factory=list)
    revision_history: list[RevisionHistoryEntry] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    model_used: str = ""
    fallback_used: bool = False
