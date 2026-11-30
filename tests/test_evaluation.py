"""Commande `evaluer` : seam 1, Qdrant en mémoire et doublures déterministes."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE
from doubles import LexicalEmbedder, ScriptedGenerator
from reranker_doubles import ReversingReranker

from rag_provence.cli import main
from rag_provence.config import Settings
from rag_provence.pipeline import REFUSAL_MESSAGE, Rag


def make_rag(reranking_enabled: bool = True) -> Rag:
    settings = replace(
        Settings(),
        retrieval_candidates=100,
        reranking_keep=2,
        reranking_enabled=reranking_enabled,
    )
    rag = Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(REFUSAL_MESSAGE),
        settings=settings,
        reranker=ReversingReranker() if reranking_enabled else None,
    )
    rag.ingest(ALL_ARTICLES)
    return rag


def candidate(
    question_id: str, question: str, page_ids: list[int], validated: bool = True
) -> dict[str, Any]:
    return {
        "id": question_id,
        "question": question,
        "type": "fait_precis" if page_ids else "sans_reponse",
        "articles_reference": [
            {"titre": "t", "page_id": page_id, "revision_id": 1, "rang_tirage": 1}
            for page_id in page_ids
        ],
        "validee_par_auteur": validated,
    }


def write_questions(path: Path) -> Path:
    questions = [
        candidate(
            "Q01", "Quand le village de Valmoriane a-t-il été fondé ?", [VALMORIANE.page_id]
        ),
        candidate("Q02", "Quelle est la hauteur de la tour de Pierrefaucon ?", [900003]),
        candidate("Q03", "Quel est le prix du pain à Valmoriane ?", [], validated=True),
        candidate("Q04", "Question non validée sur Valmoriane ?", [900002], validated=False),
    ]
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return path


def ollama_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        models = [
            {"name": "ministral-3:8b", "digest": "digest-llm"},
            {"name": "qwen3-embedding:0.6b", "digest": "digest-emb"},
        ]
        return httpx.Response(200, json={"models": models})

    return httpx.MockTransport(handler)


def run(tmp_path: Path, rag: Rag, name: str = "resultats.json") -> dict[str, Any]:
    output = tmp_path / name
    code = main(
        ["evaluer", "--questions", str(write_questions(tmp_path / "q.json")),
         "--sortie", str(output)],
        settings=rag.settings,
        transport=ollama_transport(),
        rag=rag,
    )
    assert code == 0
    result: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
    return result


@pytest.fixture(autouse=True)
def hugging_face_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = tmp_path / "hf" / "models--BAAI--bge-reranker-v2-m3" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))


def test_les_metriques_comparent_la_recherche_avec_et_sans_reranking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = run(tmp_path, make_rag())

    without = result["metriques"]["sans_reranking"]
    with_reranking = result["metriques"]["avec_reranking"]
    assert without["hit@1"] == 1.0
    assert without["mrr"] == 1.0
    # La doublure inverse l'ordre : les bons Passages passent après les autres.
    assert with_reranking["hit@1"] == 0.0
    assert with_reranking["mrr"] < without["mrr"]
    table = capsys.readouterr().out
    assert "hit@1" in table and "MRR" in table


def test_seules_les_questions_validees_sont_retenues(tmp_path: Path) -> None:
    result = run(tmp_path, make_rag())

    assert result["jeu"]["questions_validees"] == 3
    assert result["jeu"]["avec_reference"] == 2
    assert result["jeu"]["sans_reponse"] == 1
    assert [q["id"] for q in result["questions"]] == ["Q01", "Q02"]


def test_la_question_sans_reponse_est_consignee_hors_des_metriques(
    tmp_path: Path,
) -> None:
    result = run(tmp_path, make_rag())

    [unanswerable] = result["sans_reponse"]
    assert unanswerable["id"] == "Q03"
    assert unanswerable["refus"] is True
    assert unanswerable["reponse"] == REFUSAL_MESSAGE


def test_le_fichier_consigne_reglages_versions_date_et_taille_du_corpus(
    tmp_path: Path,
) -> None:
    result = run(tmp_path, make_rag())

    assert result["reglages"]["retrieval_candidates"] == 100
    assert result["reglages"]["passage_max_chars"] == 1500
    assert result["reglages"]["llm_temperature"] == 0.0
    assert result["reglages"]["llm_seed"] == 42
    assert result["reglages"]["recherche"] == "exacte"
    assert result["modeles"]["llm"] == {"nom": "ministral-3:8b", "digest": "digest-llm"}
    assert result["modeles"]["embeddings"]["digest"] == "digest-emb"
    assert result["modeles"]["reranker"]["revision"] == "abc123"
    assert result["corpus"]["articles"] == len(ALL_ARTICLES)
    assert result["corpus"]["passages"] > len(ALL_ARTICLES)
    assert result["date"][:2] == "20"


def test_deux_executions_donnent_les_memes_metriques(tmp_path: Path) -> None:
    rag = make_rag()

    first = run(tmp_path, rag, "a.json")
    second = run(tmp_path, rag, "b.json")

    assert first["metriques"] == second["metriques"]
    assert first["questions"] == second["questions"]


def test_sans_reranking_active_l_evaluation_refuse_de_mesurer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rag = make_rag(reranking_enabled=False)

    code = main(
        ["evaluer", "--questions", str(write_questions(tmp_path / "q.json")),
         "--sortie", str(tmp_path / "r.json")],
        settings=rag.settings,
        transport=ollama_transport(),
        rag=rag,
    )

    assert code == 1
    assert "RERANKING_ENABLED" in capsys.readouterr().err


def test_une_version_introuvable_est_consignee_inconnue_avec_avertissement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cache vide pour le reranker, /api/tags en échec pour les modèles Ollama.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "vide"))
    failing = httpx.MockTransport(lambda request: httpx.Response(500))
    output = tmp_path / "r.json"
    rag = make_rag()

    code = main(
        ["evaluer", "--questions", str(write_questions(tmp_path / "q.json")),
         "--sortie", str(output)],
        settings=rag.settings,
        transport=failing,
        rag=rag,
    )

    assert code == 0
    modeles = json.loads(output.read_text(encoding="utf-8"))["modeles"]
    assert modeles["llm"]["digest"] == "inconnue"
    assert modeles["embeddings"]["digest"] == "inconnue"
    assert modeles["reranker"]["revision"] == "inconnue"
    captured = capsys.readouterr()
    assert "inconnue" in captured.err


def test_plusieurs_instantanes_du_reranker_donnent_une_version_inconnue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "hf" / "models--BAAI--bge-reranker-v2-m3" / "snapshots" / "def456"
    other.mkdir(parents=True)

    result = run(tmp_path, make_rag())

    assert result["modeles"]["reranker"]["revision"] == "inconnue"
    assert "reranker" in capsys.readouterr().err
