# MCP-Powered Autonomous Research Agent

FastAPI service that uses a LangGraph tool-calling agent to research questions with
Tavily web search, uploaded documents in a persistent Chroma RAG store, and optional
tools from one or more MCP servers.

## Requirements

- Python 3.11+
- A Groq API key (GPT-OSS 120B)
- A Tavily API key
- Optional: one or more MCP servers compatible with `langchain-mcp-adapters`

## Run locally

```powershell
cd research-agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` and `TAVILY_API_KEY` in `.env`. The agent uses Groq's
`openai/gpt-oss-120b` model for tool-calling and Chroma's local default embeddings
for RAG; no OpenAI API key is needed. Then start the API:

```powershell
uvicorn app.main:app --reload
```

Open the Streamlit frontend at `http://127.0.0.1:8501`. The interactive API
documentation is available at `http://127.0.0.1:8000/docs`.

The frontend includes configurable search depth, result count, recency and domain
filters, answer language selection, saved research, report downloads, and a
knowledge-base manager for pasted text and TXT, Markdown, or PDF files. Research
history is stored in `HISTORY_DATABASE_PATH`; Chroma stores indexed document chunks
in `CHROMA_PERSIST_DIRECTORY`. Re-indexing a source replaces its previous chunks.

## Advanced AI features

The research engine now includes 30 advanced capabilities:

1. Quick, deep-research, and critical-review modes.
2. Structured research planning for deep modes.
3. Query-intent classification.
4. Automatic query language detection.
5. YAKE keyphrase extraction.
6. Named-entity extraction in the structured plan.
7. Multi-query research decomposition.
8. Generated counterpoints in critical mode.
9. Concurrent LangGraph tool execution.
10. Configurable Tavily result counts.
11. Search-depth selection.
12. Recency filtering.
13. Domain allowlists.
14. Domain exclusions.
15. Multilingual answer output.
16. Captured source URLs.
17. Citation-coverage analysis.
18. Heuristic evidence-strength reporting.
19. User feedback for source domains.
20. A feedback-trained logistic-regression source model.
21. Learned source-quality scores when enough labels are available.
22. Local neural dense retrieval through Chroma embeddings.
23. Local TF-IDF lexical retrieval.
24. Reciprocal-rank fusion of retrieval results.
25. MMR-style result diversity.
26. NMF topic discovery over indexed text.
27. Per-chunk language metadata.
28. Per-chunk extracted keywords.
29. Stable chunk identifiers to avoid duplicate indexing.
30. Replacement and cleanup of stale chunks when a source is updated.

The learned source score is only a prediction from your own domain feedback, not
an objective measure of truth. Evidence-strength labels are transparent heuristics,
not calibrated probabilities.

For deployments beyond localhost, set `API_ACCESS_TOKEN` in the backend `.env` and
the matching `RESEARCH_API_TOKEN` in the frontend shell environment. The API also
supports request IDs, a per-client rate limit, health/readiness endpoints, request
metrics, and a short-lived research-result cache.

To run the Streamlit frontend in a second terminal:

```powershell
cd research-agent
.\.venv\Scripts\Activate.ps1
streamlit run frontend/streamlit_app.py
```

The frontend connects to `http://127.0.0.1:8000` by default. Set
`RESEARCH_API_URL` to use a different backend URL.

## Configure MCP servers

Set `MCP_SERVERS_JSON` to a JSON object in the format accepted by
`langchain-mcp-adapters`. For example:

```json
{
  "filesystem": {
    "transport": "stdio",
    "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:\\research"]
  }
}
```

MCP servers are optional. When configured, their tools are discovered at startup
and made available to the LangGraph agent alongside web search and RAG.
Only configure MCP servers and commands that you trust; stdio servers run as local
processes under the API service account.

## API

- `GET /health` — liveness check.
- `POST /documents` — index pasted text into the local vector store.
- `POST /documents/upload` — index a TXT, Markdown, or PDF file (up to 10 MB).
- `GET /documents` and `DELETE /documents?source=...` — manage indexed sources.
- `POST /research` — run an autonomous research session.
- `GET /history` — search saved reports; `GET` and `DELETE /history/{id}` manage one.
- `GET /analytics/topics` — discover topics with local NMF modeling.
- `POST /source-feedback` — train the local domain-quality classifier from labels.
- `GET /metrics` and `/ready` — request metrics and readiness checks.

Example request:

```json
{
  "question": "Compare the latest evidence on heat pumps and gas furnaces."
}
```

Index a document with:

```json
{
  "source": "https://example.org/report",
  "text": "Document text to make searchable by the research agent."
}
```

Run the focused tests with `pytest`.
