from app.services.history import ResearchHistory


def test_history_persists_searches_filters_and_deletes(tmp_path):
    history_path = str(tmp_path / "history.sqlite3")
    history = ResearchHistory(history_path)
    research_id = history.add(
        "Battery storage",
        "Evidence-backed answer",
        ["tavily_search"],
        ["https://example.org/source"],
    )

    reopened = ResearchHistory(history_path)
    record = reopened.get(research_id)
    assert record is not None
    assert record["research_id"] == research_id
    assert record["question"] == "Battery storage"
    assert record["answer"] == "Evidence-backed answer"
    assert record["tools_used"] == ["tavily_search"]
    assert record["sources"] == ["https://example.org/source"]
    assert record["analysis"] is None
    assert record["created_at"]
    assert [item["research_id"] for item in reopened.list(query="battery")] == [
        research_id
    ]
    assert reopened.list(query="missing") == []
    assert reopened.delete(research_id) is True
    assert reopened.get(research_id) is None
    assert reopened.delete(research_id) is False


def test_history_migrates_existing_database(tmp_path):
    import sqlite3

    history_path = str(tmp_path / "old-history.sqlite3")
    with sqlite3.connect(history_path) as connection:
        connection.execute(
            """
            CREATE TABLE research_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                tools_used TEXT NOT NULL,
                sources TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO research_history (question, answer, tools_used, sources)
            VALUES (?, ?, ?, ?)
            """,
            ("Old report", "Saved answer", "[]", "[]"),
        )

    migrated = ResearchHistory(history_path).get(1)

    assert migrated is not None
    assert migrated["question"] == "Old report"
    assert migrated["analysis"] is None
