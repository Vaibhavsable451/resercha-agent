from app.services.evidence import assess_evidence
from app.services.knowledge_base import KnowledgeBase
from app.services.source_feedback import SourceFeedbackModel
from app.services.text_analysis import analyze_text, classify_query_intent


def test_text_analysis_extracts_language_and_keywords():
    analysis = analyze_text(
        "Battery storage systems provide grid balancing and renewable energy storage."
    )

    assert analysis["language"] == "en"
    assert analysis["keywords"]
    assert classify_query_intent("Compare solar and wind energy") == "comparison"


def test_source_feedback_trains_a_supervised_model(tmp_path):
    model = SourceFeedbackModel(str(tmp_path / "feedback.sqlite3"))
    model.record("https://science.gov", True)
    model.record("https://research.edu", True)
    model.record("https://trusted-journal.org", True)
    model.record("https://clickbait.example", False)
    model.record("https://fake-news.invalid", False)

    assert model.status()["trained"] is True
    assert model.predict("https://science.gov") is not None


def test_knowledge_base_topics_and_hybrid_ranking():
    documents = [
        "solar energy photovoltaic panels renewable power",
        "solar farms generate renewable electricity",
        "battery storage grid electricity capacity",
        "battery systems store renewable energy",
    ]

    class FakeVectorStore:
        def get(self, include, limit=None):
            return {
                "documents": documents,
                "metadatas": [
                    {"source": f"report-{index}", "chunk": index}
                    for index in range(len(documents))
                ],
            }

        def similarity_search(self, query, k):
            return []

    knowledge_base = KnowledgeBase.__new__(KnowledgeBase)
    knowledge_base.vector_store = FakeVectorStore()
    topic_result = knowledge_base.analyze_topics(topic_count=2)
    hybrid_results = knowledge_base._hybrid_search("photovoltaic solar panels")

    assert topic_result["available"] is True
    assert len(topic_result["topics"]) == 2
    assert "solar" in hybrid_results[0].page_content


def test_evidence_metrics_require_diverse_linked_sources(tmp_path):
    feedback = SourceFeedbackModel(str(tmp_path / "quality.sqlite3"))
    evidence = assess_evidence(
        answer="The evidence supports this conclusion (https://a.org/report).",
        sources=["https://a.org/report", "https://b.edu/study"],
        mode="deep",
        intent="fact_finding",
        detected_language="en",
        keywords=["evidence"],
        entities=["Example"],
        planned_queries=["evidence study"],
        source_feedback=feedback,
    )

    assert evidence.source_count == 2
    assert evidence.distinct_domains == 2
    assert evidence.citation_coverage == 0.5
    assert evidence.evidence_strength == "moderate"
