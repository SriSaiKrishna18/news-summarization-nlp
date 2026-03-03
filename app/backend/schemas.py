"""
Enhanced Pydantic request/response models for the FastAPI summarization API.
Includes schemas for all 6 enhancements.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal


# ── Request Models ──────────────────────────────────────────────────────────

class ArticleRequest(BaseModel):
    """Request body for the /summarize endpoint."""
    text: str = Field(
        ..., min_length=100,
        description="Article text to summarize (minimum 50 words)",
    )
    max_length: int = Field(default=150, ge=30, le=500)
    min_length: int = Field(default=30, ge=10, le=200)
    method: str = Field(
        default="hybrid",
        pattern="^(hybrid|abstractive|extractive)$",
    )
    num_beams: int = Field(default=4, ge=1, le=10)
    run_audit: bool = Field(default=True, description="Run faithfulness audit")
    run_citations: bool = Field(default=True, description="Run citation grounding")


class URLRequest(BaseModel):
    """Request body for the /summarize-url endpoint."""
    url: str = Field(..., description="URL of the news article")
    max_length: int = Field(default=150, ge=30, le=500)
    min_length: int = Field(default=30, ge=10, le=200)
    method: str = Field(default="hybrid", pattern="^(hybrid|abstractive|extractive)$")
    run_audit: bool = Field(default=True)


class MultiArticleRequest(BaseModel):
    """Request body for the /multi-summarize endpoint."""
    articles: List[dict] = Field(
        ..., min_length=2,
        description='List of {"source": "BBC", "text": "...", "title": "..."}',
    )
    max_length: int = Field(default=200, ge=50, le=500)


class TimelineRequest(BaseModel):
    """Request body for the /timeline endpoint."""
    articles: List[dict] = Field(
        ..., min_length=2,
        description='List of {"text": "...", "title": "...", "source": "...", "publish_date": "YYYY-MM-DD"}',
    )


class EvaluateRequest(BaseModel):
    """Request body for the /evaluate endpoint."""
    article: str = Field(..., min_length=100)
    summary: str = Field(..., min_length=10)
    reference: Optional[str] = Field(default=None)


# ── Response Models — Enhancement 1 (Hallucination) ──────────────────────

class FaithfulnessSentence(BaseModel):
    text: str
    verdict: str  # SUPPORTED | CONTRADICTED | UNVERIFIED
    confidence: float
    entailment_score: float
    contradiction_score: float


# ── Response Models — Enhancement 3 (Citation) ──────────────────────────

class CitationLink(BaseModel):
    summary_sentence: str
    source_sentences: List[str] = []
    similarity_scores: List[float] = []
    is_grounded: bool = False


# ── Response Models — Enhancement 2 (Conflict) ──────────────────────────

class ConflictReport(BaseModel):
    sources_analyzed: List[str] = []
    agreed_facts: List[dict] = []
    conflicts: List[dict] = []
    unique_claims: List[dict] = []
    conflict_score: float = 0.0


# ── Response Models — Enhancement 4 (Timeline) ──────────────────────────

class TimelineEvent(BaseModel):
    date: str
    source: str
    title: str = ""
    summary: str
    is_major_development: bool = False
    changes_from_previous: dict = {}


# ── Main Response Models ──────────────────────────────────────────────────

class EnhancedSummaryResponse(BaseModel):
    """Full response with all enhancement data."""
    # Core
    summary: str
    domain: str = "general"
    compression_ratio: float = 0.0
    word_count_original: int = 0
    word_count_summary: int = 0
    method_used: str = "hybrid"
    title: Optional[str] = None

    # Enhancement 1 — Faithfulness
    faithfulness_score: Optional[float] = None
    faithfulness_audit: List[FaithfulnessSentence] = []

    # Enhancement 3 — Citations
    citation_grounding: List[CitationLink] = []
    overall_grounding_score: Optional[float] = None

    # Enhancement 2 — Conflicts (multi-source only)
    conflict_report: Optional[ConflictReport] = None
    unified_summary: Optional[str] = None

    # Enhancement 4 — Timeline (timeline mode only)
    timeline: Optional[List[TimelineEvent]] = None

    # Metrics
    metrics: Optional[dict] = None
    processing_time_seconds: float = 0.0
    model_used: str = "t5-small"
    adapter_used: str = "general"


class SummaryResponse(BaseModel):
    """Simple response body for basic summarization."""
    summary: str
    word_count_original: int
    word_count_summary: int
    compression_ratio: float
    method_used: str
    title: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    version: str
    enhancements: List[str] = []


class ErrorResponse(BaseModel):
    detail: str
    status_code: int
