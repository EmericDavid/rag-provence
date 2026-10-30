"""API web : route de question (non streamée à ce stade)."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag_provence.errors import DependencyError
from rag_provence.health import HealthChecker
from rag_provence.pipeline import Rag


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
        answer = rag.ask(request.question)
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

    return app
