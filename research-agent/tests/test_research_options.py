import pytest
from pydantic import ValidationError

from app.models import ResearchRequest


def test_research_request_accepts_search_options():
    request = ResearchRequest(
        question="How is grid-scale storage changing?",
        max_results=8,
        search_depth="advanced",
        time_range="week",
        include_domains=["energy.gov"],
        language="English",
        use_knowledge_base=False,
        use_mcp_tools=False,
    )

    assert request.max_results == 8
    assert request.search_depth == "advanced"
    assert request.time_range == "week"
    assert request.include_domains == ["energy.gov"]
    assert request.language == "English"
    assert not request.use_knowledge_base
    assert not request.use_mcp_tools


def test_research_request_rejects_out_of_range_search_result_count():
    with pytest.raises(ValidationError):
        ResearchRequest(question="A valid research question", max_results=11)
