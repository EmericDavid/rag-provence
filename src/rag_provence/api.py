"""API web : routes de question (avec et sans flux), de santé, et page statique."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_provence.errors import DependencyError
from rag_provence.health import HealthChecker
from rag_provence.pipeline import Answer, Completed, Fragment, Rag

logger = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "static" / "index.html"

# Message montré à la page quand l'erreur n'est pas une dépendance connue : le
# détail technique reste dans le journal du serveur.
UNEXPECTED_ERROR_MESSAGE = (
    "Une erreur inattendue s'est produite. Réessayez dans un instant ; "
    "si elle persiste, consultez le journal du serveur."
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class SourceModel(BaseModel):
    number: int
    article_title: str
    section_title: str
    article_url: str
    revision_id: int
    permalink: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceModel]
    refused: bool


class DependencyModel(BaseModel):
    name: str
    ok: bool
    message: str


class HealthResponse(BaseModel):
    ok: bool
    dependencies: list[DependencyModel]


def _answer_body(answer: Answer) -> AskResponse:
    return AskResponse(
        answer=answer.text,
        sources=[
            SourceModel(
                number=s.number,
                article_title=s.article_title,
                section_title=s.section_title,
                article_url=s.article_url,
                revision_id=s.revision_id,
                permalink=s.permalink,
            )
            for s in answer.sources
        ],
        refused=answer.refused,
    )


def _event(name: str, data: dict[str, Any]) -> str:
    """Un événement SSE : une ligne `event`, une ligne `data` en JSON, une ligne vide."""
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_events(rag: Rag, question: str) -> Iterator[str]:
    try:
        for event in rag.ask_stream(question):
            if isinstance(event, Fragment):
                yield _event("fragment", {"text": event.text})
            elif isinstance(event, Completed):
                yield _event("final", _answer_body(event.answer).model_dump())
    except DependencyError as error:
        # Message déjà rédigé en français, avec l'action à faire.
        yield _event("error", {"message": str(error)})
    except Exception:
        logger.exception("Erreur inattendue pendant la réponse")
        yield _event("error", {"message": UNEXPECTED_ERROR_MESSAGE})


def create_app(rag: Rag, health: HealthChecker | None = None) -> FastAPI:
    """`health` permet d'injecter un contrôle simulé (tests)."""
    app = FastAPI(title="Assistant RAG Provence")
    checker = health if health is not None else HealthChecker(rag.settings)

    @app.get("/health")
    def get_health() -> JSONResponse:
        report = checker.check()
        body = HealthResponse(
            ok=report.ok,
            dependencies=[
                DependencyModel(name=d.name, ok=d.ok, message=d.message)
                for d in report.dependencies
            ],
        )
        return JSONResponse(
            status_code=200 if report.ok else 503, content=body.model_dump()
        )

    @app.exception_handler(DependencyError)
    def dependency_error(request: Request, error: DependencyError) -> JSONResponse:
        # Message déjà rédigé en français, avec l'action à faire.
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.post("/ask")
    def ask(request: AskRequest) -> AskResponse:
        return _answer_body(rag.ask(request.question))

    @app.post("/ask/stream")
    def ask_stream(request: AskRequest) -> StreamingResponse:
        """Réponse en flux SSE : événements `fragment`, puis `final` ou `error`."""
        return StreamingResponse(
            _stream_events(rag, request.question),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html; charset=utf-8")

    return app
