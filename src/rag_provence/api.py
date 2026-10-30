"""API web : route de question (non streamée à ce stade)."""

from fastapi import FastAPI
from pydantic import BaseModel, Field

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


def create_app(rag: Rag) -> FastAPI:
    app = FastAPI(title="Assistant RAG Provence")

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
