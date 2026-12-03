import hashlib
import hmac
import json
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.config import Settings
from app.graph import build_research_graph
from app.models import (
    DocumentRequest,
    DocumentResponse,
    ResearchHistoryItem,
    ResearchAnalysis,
    ResearchPlan,
    ResearchRequest,
    ResearchResponse,
    SourceFeedbackRequest,
    SourceSummary,
    TopicModelResponse,
)
from app.response import build_response
from app.services.cache import ResearchCache
from app.services.evidence import assess_evidence
from app.services.history import ResearchHistory
from app.services.knowledge_base import KnowledgeBase
from app.services.research_planner import create_research_plan
from app.services.source_feedback import SourceFeedbackModel
from app.services.text_analysis import analyze_text, classify_query_intent

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 250
MAX_EXTRACTED_CHARACTERS = 1_000_000


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not configured.groq_api_key:
            raise RuntimeError("GROQ_API_KEY must be configured before startup.")
        if not configured.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY must be configured before startup.")
        knowledge_base = KnowledgeBase(
            persist_directory=configured.chroma_persist_directory,
        )
        mcp_client = None
        mcp_tools = []
        if configured.mcp_servers_json:
            mcp_client = MultiServerMCPClient(configured.mcp_servers_json)
            mcp_tools = await mcp_client.get_tools()
        app.state.settings = configured
        app.state.history = ResearchHistory(configured.history_database_path)
        app.state.source_feedback = SourceFeedbackModel(
            configured.history_database_path
        )
        app.state.knowledge_base = knowledge_base
        app.state.mcp_client = mcp_client
        app.state.mcp_tools = mcp_tools
        app.state.research_cache = ResearchCache(configured.research_cache_seconds)
        app.state.rate_buckets = {}
        app.state.metrics = Counter()
        app.state.request_duration_seconds = 0.0
        yield

    app = FastAPI(
        title="MCP Research Agent",
        description="Autonomous research with LangGraph, Tavily, MCP, and local RAG.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_controls(request: Request, call_next) -> Response:
        request_id = uuid4().hex
        request.state.request_id = request_id
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket: deque[float] = request.app.state.rate_buckets.setdefault(
            client_host,
            deque(),
        )
        while bucket and now - bucket[0] >= 60:
            bucket.popleft()

        protected = request.url.path.startswith(
            ("/research", "/history", "/documents", "/analytics", "/source-feedback")
        )
        if configured.api_access_token and protected:
            supplied = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(supplied, configured.api_access_token):
                response = JSONResponse(
                    status_code=401,
                    content={"detail": "A valid X-API-Key header is required."},
                )
                response.headers["X-Request-ID"] = request_id
                return response

        if request.url.path != "/health":
            if len(bucket) >= configured.api_rate_limit_per_minute:
                retry_after = max(1, int(60 - (now - bucket[0])))
                response = JSONResponse(
                    status_code=429,
                    content={"detail": "Request rate limit exceeded; retry shortly."},
                )
                response.headers["Retry-After"] = str(retry_after)
                response.headers["X-Request-ID"] = request_id
                return response
            bucket.append(now)
        started = time.perf_counter()
        response = await call_next(request)
        request.app.state.metrics[f"status_{response.status_code}"] += 1
        route = request.scope.get("route")
        route_name = route.path if route else request.url.path
        request.app.state.metrics[f"{request.method} {route_name}"] += 1
        request.app.state.request_duration_seconds += time.perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        return response

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> dict[str, int | str]:
        return {
            "status": "ready",
            "mcp_tools": len(request.app.state.mcp_tools),
        }

    @app.get("/metrics")
    async def metrics(request: Request) -> dict[str, object]:
        return {
            "requests_by_route": dict(request.app.state.metrics),
            "duration_seconds_total": round(
                request.app.state.request_duration_seconds,
                3,
            ),
            "rate_limit_per_minute": configured.api_rate_limit_per_minute,
        }

    @app.post("/research", response_model=ResearchResponse)
    async def research(
        payload: ResearchRequest,
        request: Request,
    ) -> ResearchResponse:
        cache_key = hashlib.sha256(
            json.dumps(
                payload.model_dump(mode="json"),
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        cached = request.app.state.research_cache.get(cache_key)
        cache_hit = cached is not None
        request.app.state.metrics[
            "research_cache_hits" if cache_hit else "research_cache_misses"
        ] += 1
        if cached is None:
            try:
                local_analysis = analyze_text(payload.question)
                if payload.research_mode == "quick":
                    plan = ResearchPlan(
                        intent=classify_query_intent(payload.question),
                        search_queries=[payload.question],
                    )
                else:
                    plan = await create_research_plan(
                        request.app.state.settings,
                        payload.question,
                        payload.research_mode,
                    )
                plan_context = json.dumps(
                    {
                        "intent": plan.intent,
                        "entities": plan.entities,
                        "keywords": local_analysis["keywords"],
                        "search_queries": plan.search_queries,
                        "counterpoints": plan.counterpoints,
                    },
                    ensure_ascii=False,
                )
                graph = build_research_graph(
                    request.app.state.settings,
                    request.app.state.knowledge_base,
                    request.app.state.mcp_tools if payload.use_mcp_tools else (),
                    max_results=payload.max_results,
                    search_depth=payload.search_depth,
                    time_range=payload.time_range,
                    include_domains=payload.include_domains,
                    exclude_domains=payload.exclude_domains,
                    language=payload.language,
                    research_mode=payload.research_mode,
                    use_knowledge_base=payload.use_knowledge_base,
                )
                result = await graph.ainvoke(
                    {
                        "messages": [
                            HumanMessage(
                                content=(
                                    f"Research question: {payload.question}\n\n"
                                    "Use this structured planning context to guide your "
                                    "search; verify claims against tool evidence:\n"
                                    f"{plan_context}"
                                )
                            )
                        ]
                    },
                    config={"recursion_limit": 30},
                )
            except Exception as error:
                raise HTTPException(
                    status_code=502,
                    detail=f"Research run failed: {error}",
                ) from error
            answer, tools_used, sources = build_response(result["messages"])
            if not answer.strip():
                raise HTTPException(
                    status_code=502,
                    detail="The research agent completed without producing an answer.",
                )
            analysis = assess_evidence(
                answer,
                sources,
                mode=payload.research_mode,
                intent=plan.intent,
                detected_language=str(local_analysis["language"]),
                keywords=list(local_analysis["keywords"]),
                entities=plan.entities,
                planned_queries=plan.search_queries,
                source_feedback=request.app.state.source_feedback,
            )
            cached = {
                "answer": answer,
                "tools_used": tools_used,
                "sources": sources,
                "analysis": analysis.model_dump(),
            }
            request.app.state.research_cache.set(cache_key, cached)

        analysis = ResearchAnalysis.model_validate(cached["analysis"])
        research_id = request.app.state.history.add(
            payload.question,
            cached["answer"],
            cached["tools_used"],
            cached["sources"],
            analysis=analysis.model_dump(),
        )
        return ResearchResponse(
            research_id=research_id,
            answer=cached["answer"],
            tools_used=cached["tools_used"],
            sources=cached["sources"],
            analysis=analysis,
            cache_hit=cache_hit,
        )

    @app.get("/history", response_model=list[ResearchHistoryItem])
    async def list_history(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
        q: str | None = Query(default=None, max_length=200),
    ) -> list[ResearchHistoryItem]:
        return request.app.state.history.list(limit=limit, query=q)

    @app.get("/history/{research_id}", response_model=ResearchHistoryItem)
    async def get_history(
        research_id: int,
        request: Request,
    ) -> ResearchHistoryItem:
        record = request.app.state.history.get(research_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Research history not found.")
        return record

    @app.delete("/history/{research_id}")
    async def delete_history(research_id: int, request: Request) -> dict[str, bool]:
        if not request.app.state.history.delete(research_id):
            raise HTTPException(status_code=404, detail="Research history not found.")
        return {"deleted": True}

    @app.post("/documents", response_model=DocumentResponse)
    def add_document(
        payload: DocumentRequest,
        request: Request,
    ) -> DocumentResponse:
        try:
            count = request.app.state.knowledge_base.add_document(
                payload.text,
                payload.source,
            )
            request.app.state.research_cache.clear()
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail=f"Document indexing failed: {error}",
            ) from error
        return DocumentResponse(chunks_added=count, source=payload.source)

    @app.post("/documents/upload", response_model=DocumentResponse)
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
    ) -> DocumentResponse:
        filename = Path((file.filename or "").replace("\\", "/")).name
        extension = Path(filename).suffix.lower()
        if extension not in {".txt", ".md", ".pdf"}:
            raise HTTPException(
                status_code=415,
                detail="Upload a .txt, .md, or .pdf file.",
            )
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        await file.close()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Documents must be 10 MB or smaller.",
            )

        if extension == ".pdf":
            try:
                reader = PdfReader(BytesIO(contents), strict=False)
                if len(reader.pages) > MAX_PDF_PAGES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"PDFs are limited to {MAX_PDF_PAGES} pages.",
                    )
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except PdfReadError as error:
                raise HTTPException(status_code=422, detail="Could not read the PDF.") from error
        else:
            try:
                text = contents.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise HTTPException(
                    status_code=422,
                    detail="Text and Markdown uploads must use UTF-8 encoding.",
                ) from error

        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text was found in the uploaded file.",
            )
        if len(text) > MAX_EXTRACTED_CHARACTERS:
            raise HTTPException(
                status_code=413,
                detail="Extracted document text exceeds the 1,000,000 character limit.",
            )
        try:
            count = request.app.state.knowledge_base.add_document(text, filename)
            request.app.state.research_cache.clear()
        except Exception as error:
            raise HTTPException(
                status_code=502,
                detail=f"Document indexing failed: {error}",
            ) from error
        return DocumentResponse(chunks_added=count, source=filename)

    @app.get("/documents", response_model=list[SourceSummary])
    async def list_documents(request: Request) -> list[SourceSummary]:
        return request.app.state.knowledge_base.list_sources()

    @app.delete("/documents")
    async def delete_document(
        request: Request,
        source: str = Query(min_length=1, max_length=500),
    ) -> dict[str, str]:
        if not request.app.state.knowledge_base.delete_source(source):
            raise HTTPException(status_code=404, detail="Document source not found.")
        request.app.state.research_cache.clear()
        return {"deleted": source}

    @app.get("/analytics/topics", response_model=TopicModelResponse)
    def analyze_topics(
        request: Request,
        topic_count: int = Query(default=5, ge=2, le=10),
    ) -> TopicModelResponse:
        return request.app.state.knowledge_base.analyze_topics(topic_count)

    @app.post("/source-feedback")
    async def source_feedback(
        payload: SourceFeedbackRequest,
        request: Request,
    ) -> dict[str, int | bool]:
        try:
            result = request.app.state.source_feedback.record(
                payload.url,
                payload.trusted,
            )
            request.app.state.research_cache.clear()
            return result
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/source-feedback/status")
    async def source_feedback_status(request: Request) -> dict[str, int | bool]:
        return request.app.state.source_feedback.status()

    return app


app = create_app()
