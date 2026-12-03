from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_tavily.tavily_search import TavilySearchAPIWrapper
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.config import Settings
from app.services.knowledge_base import KnowledgeBase

SYSTEM_PROMPT = """You are an autonomous research assistant. Use web search, the local
knowledge base, and available MCP tools when they can help answer the user's question.
Cross-check important claims, distinguish evidence from inference, and cite URLs or
document sources inline whenever the tools provide them. If evidence is insufficient,
say so rather than inventing facts. Give a clear, concise answer."""


def build_research_graph(
    settings: Settings,
    knowledge_base: KnowledgeBase,
    mcp_tools: Sequence[BaseTool] = (),
    *,
    max_results: int = 5,
    search_depth: str = "basic",
    time_range: str | None = None,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    language: str | None = None,
    research_mode: str = "deep",
    use_knowledge_base: bool = True,
) -> Any:
    tools = [
        TavilySearch(
            max_results=max_results,
            search_depth=search_depth,
            time_range=time_range,
            include_domains=include_domains or None,
            exclude_domains=exclude_domains or None,
            api_wrapper=TavilySearchAPIWrapper(
                tavily_api_key=settings.tavily_api_key
            ),
        )
    ]
    if use_knowledge_base:
        tools.append(knowledge_base.as_tool())
    tools.extend(mcp_tools)

    model = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
    ).bind_tools(tools)
    system_prompt = SYSTEM_PROMPT
    if language:
        system_prompt += f"\nRespond in {language}."
    if research_mode == "critical":
        system_prompt += (
            "\nActively search for counter-evidence, compare conflicting sources, "
            "and clearly separate established facts from uncertainty."
        )
    async def call_model(state: MessagesState) -> dict[str, list[Any]]:
        response = await model.ainvoke(
            [SystemMessage(content=system_prompt), *state["messages"]]
        )
        return {"messages": [response]}

    def route_after_model(state: MessagesState) -> str:
        if state["messages"][-1].tool_calls:
            return "tools"
        return END

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_model,
        {"tools": "tools", END: END},
    )
    builder.add_edge("tools", "agent")
    return builder.compile()
