from frontend.reports import build_markdown_report, build_pdf_report


def test_reports_include_question_answer_and_sources():
    result = {
        "question": "How does grid storage work?",
        "answer": "It stores energy for later.",
        "sources": ["https://example.org/report"],
        "tools_used": ["tavily_search"],
    }

    markdown = build_markdown_report(result)
    pdf = build_pdf_report(result)

    assert "**Question:** How does grid storage work?" in markdown
    assert "https://example.org/report" in markdown
    assert pdf.startswith(b"%PDF-")
