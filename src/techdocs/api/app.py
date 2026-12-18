"""FastAPI app: JSON API + HTMX UI (chat left, PDF.js viewer right)."""

from __future__ import annotations

import base64
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from techdocs.app import Container, build_container
from techdocs.core.config import PIPELINES, PipelineName, get_settings
from techdocs.core.errors import AudioDecodeError
from techdocs.core.logging import configure_logging, get_logger
from techdocs.core.telemetry import setup_tracing
from techdocs.core.types import Answer, Language

log = get_logger(__name__)
HERE = Path(__file__).parent
DOC_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,100}$")
templates = Jinja2Templates(directory=str(HERE / "templates"))


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    pipeline: PipelineName | None = None


def _public(ans: Answer) -> dict[str, Any]:
    data = ans.model_dump(mode="json", exclude={"retrieved"})
    data["retrieved"] = [
        {
            "chunk_id": r.chunk.chunk_id,
            "doc_id": r.chunk.doc_id,
            "page": r.chunk.page,
            "kind": r.chunk.kind.value,
            "score": round(r.score, 4),
            "source": r.source,
        }
        for r in ans.retrieved
    ]
    return data


def create_app(container: Container | None = None) -> FastAPI:
    c = container or build_container()
    s = c.settings

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(s.log_level, json=s.log_json)
        setup_tracing(s)
        yield
        c.close()

    app = FastAPI(title="TechDocs Copilot", version="0.1.0", lifespan=lifespan)
    app.state.container = c
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    if s.otel_enabled:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app, excluded_urls="health,static")
        except ImportError:  # pragma: no cover
            pass

    def doc_path(doc_id: str) -> Path:
        if not DOC_ID_RE.fullmatch(doc_id):
            raise HTTPException(400, "bad doc id")
        rec = c.store.doc(doc_id)
        if rec is None:
            raise HTTPException(404, "unknown document")
        root = Path(s.docs_dir).resolve()
        path = (root / rec.file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "file not found")
        return path

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": s.model_provider,
            "docs": len(c.store.docs()),
            "chunks": len(c.retriever.chunks),
            "pipeline": s.pipeline,
        }

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"pipelines": PIPELINES, "default": s.pipeline, "docs": c.store.docs()},
        )

    @app.get("/api/docs")
    def list_docs() -> list[dict[str, Any]]:
        return [d.__dict__ for d in c.store.docs()]

    @app.get("/api/docs/{doc_id}/pdf")
    def get_pdf(doc_id: str) -> FileResponse:
        return FileResponse(doc_path(doc_id), media_type="application/pdf")

    @app.get("/api/docs/{doc_id}/pages/{page}.png")
    def page_png(doc_id: str, page: int, dpi: int = 110) -> Response:
        path = doc_path(doc_id)
        with pymupdf.open(path) as pdf:
            if not 1 <= page <= len(pdf):
                raise HTTPException(404, "page out of range")
            png = pdf[page - 1].get_pixmap(dpi=max(36, min(dpi, 200))).tobytes("png")
        return Response(png, media_type="image/png")

    @app.post("/api/ask")
    async def ask(body: AskRequest) -> JSONResponse:
        ans = await c.answers.answer(body.question, pipeline=body.pipeline)
        return JSONResponse(_public(ans))

    @app.post("/ui/ask", response_class=HTMLResponse)
    async def ui_ask(
        request: Request,
        question: Annotated[str, Form(min_length=2, max_length=1000)],
        pipeline: Annotated[str, Form()] = "",
    ) -> HTMLResponse:
        pipe = next((p for p in PIPELINES if p == pipeline), None)
        ans = await c.answers.answer(question, pipeline=pipe)
        return templates.TemplateResponse(request, "_answer.html", {"a": ans})

    @app.post("/api/voice")
    async def voice(
        audio: Annotated[UploadFile, File()],
        lang: Annotated[str, Form()] = "",
    ) -> JSONResponse:
        data = await audio.read(s.voice_max_bytes + 1)
        if len(data) > s.voice_max_bytes:
            raise HTTPException(413, f"audio larger than {s.voice_max_bytes} bytes")
        if not data:
            raise HTTPException(400, "empty audio")
        lng = Language(lang) if lang in {x.value for x in Language} else None
        try:
            res = await c.voice.round_trip(data, lng)
        except AudioDecodeError as e:
            raise HTTPException(422, str(e)) from e
        return JSONResponse(
            {
                "transcript": res.transcript,
                "lang": res.lang.value,
                "answer": _public(res.answer),
                "audio_wav_b64": base64.b64encode(res.audio_wav).decode(),
                "timings_ms": res.timings_ms,
            }
        )

    return app


def main() -> None:  # pragma: no cover - entrypoint
    import uvicorn

    s = get_settings()
    uvicorn.run(create_app(), host=s.api_host, port=s.api_port, log_config=None)


if __name__ == "__main__":  # pragma: no cover
    main()
