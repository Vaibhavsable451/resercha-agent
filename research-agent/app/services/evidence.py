import re
from urllib.parse import urlsplit

from app.models import ResearchAnalysis, SourceQualityScore
from app.services.source_feedback import SourceFeedbackModel

ANSWER_URL_PATTERN = re.compile(r"https?://[^\s<>\"')\]]+")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def assess_evidence(
    answer: str,
    sources: list[str],
    *,
    mode: str,
    intent: str,
    detected_language: str,
    keywords: list[str],
    entities: list[str],
    planned_queries: list[str],
    source_feedback: SourceFeedbackModel,
) -> ResearchAnalysis:
    domains: set[str] = set()
    for source in sources:
        try:
            hostname = urlsplit(source).hostname
        except ValueError:
            hostname = None
        if hostname:
            domains.add(hostname.casefold().removeprefix("www."))
    cited_urls = set(ANSWER_URL_PATTERN.findall(answer))
    cited_source_count = sum(source in cited_urls for source in sources)
    citation_coverage = (
        min(1.0, cited_source_count / len(sources))
        if sources
        else 0.0
    )
    if len(sources) >= 5 and len(domains) >= 3 and citation_coverage >= 0.5:
        strength = "strong"
    elif len(sources) >= 2 and len(domains) >= 2:
        strength = "moderate"
    else:
        strength = "limited"

    predicted_trust = source_feedback.predict_many(sources)
    quality_scores = [
        SourceQualityScore(
            source=source,
            predicted_trust=predicted_trust[source],
        )
        for source in sources
    ]
    return ResearchAnalysis(
        mode=mode,
        intent=intent,
        detected_language=detected_language,
        keywords=keywords,
        entities=entities,
        planned_queries=planned_queries,
        source_count=len(sources),
        distinct_domains=len(domains),
        citation_coverage=citation_coverage,
        evidence_strength=strength,
        source_quality_scores=quality_scores,
    )
