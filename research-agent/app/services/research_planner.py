from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import Settings
from app.models import ResearchPlan


async def create_research_plan(
    settings: Settings,
    question: str,
    mode: str,
) -> ResearchPlan:
    planner = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
    ).with_structured_output(ResearchPlan)
    mode_instruction = (
        "Include plausible counterarguments and queries that could disprove the "
        "leading hypothesis."
        if mode == "critical"
        else "Split the request into distinct, answerable research questions."
    )
    result = await planner.ainvoke(
        [
            SystemMessage(
                content=(
                    "You are a research planner. Return a concise plan, not an answer. "
                    "Identify the user's intent, important named entities, and up to "
                    "five web-search queries. "
                    f"{mode_instruction}"
                )
            ),
            HumanMessage(content=question),
        ]
    )
    if not result.search_queries:
        result.search_queries = [question]
    return result
