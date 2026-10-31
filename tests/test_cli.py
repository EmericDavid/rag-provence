"""Commandes `indexer` et `demander`, avec Qdrant en mémoire et des doublures."""

from dataclasses import replace
from pathlib import Path

import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE
from doubles import LexicalEmbedder, ScriptedGenerator
from qdrant_client import QdrantClient

from rag_provence.cli import main
from rag_provence.config import Settings
from rag_provence.corpus.storage import save_article
from rag_provence.pipeline import Rag
from rag_provence.store import create_memory_client


def make_rag(embedding_model: str = "modele-a", client: QdrantClient | None = None) -> Rag:
    settings = replace(
        Settings(),
        embedding_model=embedding_model,
        retrieval_candidates=100,
        reranking_keep=100,
        reranking_enabled=False,
    )
    return Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator("Valmoriane a été fondée en 1187 [1]."),
        settings=settings,
        qdrant_client=client,
    )


def save_all(directory: Path) -> None:
    for article in ALL_ARTICLES:
        save_article(directory, article)


def test_indexer_puis_demander_affiche_la_reponse_et_ses_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path)
    rag = make_rag()

    assert main(["indexer", "--donnees", str(tmp_path)], rag=rag) == 0
    assert f"{len(ALL_ARTICLES)} articles indexés" in capsys.readouterr().out

    code = main(
        ["demander", "Quand le village de Valmoriane a-t-il été fondé ?"], rag=rag
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "Valmoriane a été fondée en 1187 [1]." in output
    assert "Sources citées :" in output
    assert "[1] Valmoriane > " in output
    assert f"oldid={VALMORIANE.revision_id}" in output


def test_indexer_sans_article_telecharge_dit_quelle_commande_lancer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["indexer", "--donnees", str(tmp_path)], rag=make_rag())

    assert code == 1
    assert "corpus telecharger" in capsys.readouterr().err


def test_changer_de_modele_d_embeddings_exige_l_option_reindexer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path)
    client = create_memory_client()
    main(["indexer", "--donnees", str(tmp_path)], rag=make_rag("modele-a", client))
    capsys.readouterr()
    other = make_rag("modele-b", client)

    refused = main(["indexer", "--donnees", str(tmp_path)], rag=other)
    assert refused == 1
    assert "--reindexer" in capsys.readouterr().err

    accepted = main(["indexer", "--donnees", str(tmp_path), "--reindexer"], rag=other)
    assert accepted == 0
