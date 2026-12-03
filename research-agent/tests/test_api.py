from io import BytesIO

from fastapi.testclient import TestClient
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from app.config import Settings
from app.main import create_app


class FakeKnowledgeBase:
    def __init__(self, persist_directory: str) -> None:
        self.documents: dict[str, str] = {}

    def add_document(self, text: str, source: str) -> int:
        self.documents[source] = text
        return 1

    def list_sources(self):
        return [
            {"source": source, "chunks": 1}
            for source in sorted(self.documents)
        ]

    def delete_source(self, source: str) -> bool:
        return self.documents.pop(source, None) is not None

    def analyze_topics(self, topic_count: int):
        return {
            "available": False,
            "document_chunks": 0,
            "topics": [],
            "reason": "No documents are indexed.",
        }


def create_test_app(monkeypatch, tmp_path, **options):
    monkeypatch.setattr("app.main.KnowledgeBase", FakeKnowledgeBase)
    return create_app(
        Settings(
            groq_api_key="test-key",
            tavily_api_key="test-key",
            chroma_persist_directory=str(tmp_path / "chroma"),
            history_database_path=str(tmp_path / "history.sqlite3"),
            **options,
        )
    )


def test_history_and_source_management_routes(monkeypatch, tmp_path):
    app = create_test_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        research_id = app.state.history.add(
            "Grid storage",
            "Research answer",
            ["tavily_search"],
            ["https://example.org"],
        )

        assert client.get("/history?q=grid").json()[0]["research_id"] == research_id
        assert client.get(f"/history/{research_id}").json()["answer"] == "Research answer"
        assert client.get("/documents").json() == []
        assert client.delete("/documents", params={"source": "missing"}).status_code == 404
        assert client.delete(f"/history/{research_id}").json() == {"deleted": True}
        assert client.get(f"/history/{research_id}").status_code == 404


def test_document_upload_rejects_unsupported_and_invalid_utf8(monkeypatch, tmp_path):
    app = create_test_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        unsupported = client.post(
            "/documents/upload",
            files={"file": ("payload.exe", b"not a document", "application/octet-stream")},
        )
        invalid_text = client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"\xff", "text/plain")},
        )

    assert unsupported.status_code == 415
    assert invalid_text.status_code == 422


def test_pdf_upload_source_listing_and_deletion(monkeypatch, tmp_path):
    app = create_test_app(monkeypatch, tmp_path)
    pdf_buffer = BytesIO()
    pdf = SimpleDocTemplate(pdf_buffer)
    pdf.build(
        [Paragraph("Evidence extracted from a test PDF.", getSampleStyleSheet()["BodyText"])]
    )

    with TestClient(app) as client:
        uploaded = client.post(
            "/documents/upload",
            files={"file": ("report.pdf", pdf_buffer.getvalue(), "application/pdf")},
        )
        listed = client.get("/documents")
        extracted_text = app.state.knowledge_base.documents["report.pdf"]
        removed = client.delete("/documents", params={"source": "report.pdf"})

    assert uploaded.status_code == 200
    assert uploaded.json()["source"] == "report.pdf"
    assert "Evidence extracted from a test PDF." in extracted_text
    assert listed.json() == [{"source": "report.pdf", "chunks": 1}]
    assert removed.json() == {"deleted": "report.pdf"}


def test_research_results_are_cached_and_return_analysis(monkeypatch, tmp_path):
    class FakeGraph:
        calls = 0

        async def ainvoke(self, state, config):
            self.calls += 1
            from types import SimpleNamespace

            return {
                "messages": [
                    SimpleNamespace(
                        type="ai",
                        tool_calls=[{"name": "tavily_search"}],
                        content="",
                    ),
                    SimpleNamespace(
                        type="tool",
                        tool_calls=[],
                        content="Evidence: https://research.example/result",
                    ),
                    SimpleNamespace(
                        type="ai",
                        tool_calls=[],
                        content="Evidence summary https://research.example/result.",
                    ),
                ]
            }

    graph = FakeGraph()
    monkeypatch.setattr("app.main.build_research_graph", lambda *args, **kwargs: graph)
    app = create_test_app(monkeypatch, tmp_path)
    payload = {
        "question": "Compare battery storage options",
        "research_mode": "quick",
        "use_knowledge_base": False,
        "use_mcp_tools": False,
    }

    with TestClient(app) as client:
        first = client.post("/research", json=payload)
        second = client.post("/research", json=payload)
        history = client.get("/history")

    assert first.status_code == 200
    assert first.json()["analysis"]["intent"] == "comparison"
    assert first.json()["sources"] == ["https://research.example/result"]
    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True
    assert first.json()["research_id"] != second.json()["research_id"]
    assert graph.calls == 1
    assert len(history.json()) == 2


def test_api_token_rate_limit_and_request_id(monkeypatch, tmp_path):
    authenticated_app = create_test_app(
        monkeypatch,
        tmp_path / "auth",
        api_access_token="test-token",
    )
    with TestClient(authenticated_app) as client:
        denied = client.get("/history")
        allowed = client.get("/history", headers={"X-API-Key": "test-token"})
    assert denied.status_code == 401
    assert denied.headers.get("X-Request-ID")
    assert allowed.status_code == 200

    limited_app = create_test_app(
        monkeypatch,
        tmp_path / "limited",
        api_rate_limit_per_minute=2,
    )
    with TestClient(limited_app) as client:
        assert client.get("/history").status_code == 200
        assert client.get("/history").status_code == 200
        limited = client.get("/history")
    assert limited.status_code == 429


def test_ml_analytics_and_source_feedback_routes(monkeypatch, tmp_path):
    app = create_test_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        ready = client.get("/ready")
        request_id = ready.headers.get("X-Request-ID")
        metrics = client.get("/metrics")
        topics = client.get("/analytics/topics")
        for url, trusted in [
            ("https://science.gov", True),
            ("https://research.edu", True),
            ("https://journal.org", True),
            ("https://clickbait.example", False),
        ]:
            feedback = client.post(
                "/source-feedback",
                json={"url": url, "trusted": trusted},
            )
            assert feedback.status_code == 200
        model_status = client.get("/source-feedback/status")

    assert ready.json() == {"status": "ready", "mcp_tools": 0}
    assert request_id
    assert "GET /ready" in metrics.json()["requests_by_route"]
    assert topics.json()["available"] is False
    assert model_status.json()["trained"] is True
    assert model_status.json()["labels"] == 4
