from typing import Literal

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    research_mode: Literal["quick", "deep", "critical"] = "deep"
    max_results: int = Field(default=5, ge=1, le=10)
    search_depth: Literal["basic", "advanced", "fast", "ultra-fast"] = "basic"
    time_range: Literal["day", "week", "month", "year"] | None = None
    include_domains: list[str] = Field(default_factory=list, max_length=10)
    exclude_domains: list[str] = Field(default_factory=list, max_length=10)
    language: Literal[
        "English",
        "Spanish",
        "French",
        "German",
        "Hindi",
        "Japanese",
        "Chinese",
    ] | None = None
    use_knowledge_base: bool = True
    use_mcp_tools: bool = True


class ResearchPlan(BaseModel):
    intent: Literal[
        "comparison",
        "explanation",
        "fact_finding",
        "forecast",
        "review",
        "other",
    ] = "other"
    entities: list[str] = Field(default_factory=list, max_length=20)
    search_queries: list[str] = Field(default_factory=list, max_length=5)
    counterpoints: list[str] = Field(default_factory=list, max_length=5)


class SourceQualityScore(BaseModel):
    source: str
    predicted_trust: float | None = None


class ResearchAnalysis(BaseModel):
    mode: Literal["quick", "deep", "critical"]
    intent: str
    detected_language: str
    keywords: list[str]
    entities: list[str]
    planned_queries: list[str]
    source_count: int
    distinct_domains: int
    citation_coverage: float
    evidence_strength: Literal["limited", "moderate", "strong"]
    source_quality_scores: list[SourceQualityScore] = Field(default_factory=list)


class SourceFeedbackRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    trusted: bool


class Topic(BaseModel):
    label: str
    keywords: list[str]
    chunks: int


class TopicModelResponse(BaseModel):
    available: bool
    document_chunks: int
    topics: list[Topic] = Field(default_factory=list)
    reason: str | None = None


class ResearchResponse(BaseModel):
    research_id: int
    answer: str
    tools_used: list[str]
    sources: list[str]
    analysis: ResearchAnalysis | None = None
    cache_hit: bool = False


class ResearchHistoryItem(ResearchResponse):
    question: str
    created_at: str


class SourceSummary(BaseModel):
    source: str
    chunks: int


class DocumentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    source: str = Field(min_length=1, max_length=500)


class DocumentResponse(BaseModel):
    chunks_added: int
    source: str
