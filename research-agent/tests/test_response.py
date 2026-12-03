from types import SimpleNamespace

from app.response import build_response


def test_build_response_collects_answer_tools_and_citations():
    messages = [
        SimpleNamespace(
            type="ai",
            tool_calls=[{"name": "tavily_search"}, {"name": "search_knowledge_base"}],
            content="",
        ),
        SimpleNamespace(
            type="tool",
            tool_calls=[],
            content='{"results":[{"url":"https://example.org/report"}]}',
        ),
        SimpleNamespace(
            type="ai",
            tool_calls=[{"name": "tavily_search"}],
            content="",
        ),
        SimpleNamespace(
            type="tool",
            tool_calls=[],
            content="more results https://example.org/report.",
        ),
        SimpleNamespace(type="ai", tool_calls=[], content="Answer with evidence."),
    ]

    assert build_response(messages) == (
        "Answer with evidence.",
        ["tavily_search", "search_knowledge_base"],
        ["https://example.org/report"],
    )


def test_build_response_handles_block_content_and_no_answer():
    blocks = [
        {"type": "text", "text": "First paragraph"},
        {"type": "image", "data": "ignored"},
        {"type": "text", "text": "Second paragraph"},
    ]

    assert build_response(
        [SimpleNamespace(type="ai", tool_calls=[], content=blocks)]
    ) == ("First paragraph\nSecond paragraph", [], [])
    assert build_response([]) == ("", [], [])
