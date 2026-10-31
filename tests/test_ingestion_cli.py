"""Seam 1 : la commande `indexer` du Corpus (progression, bilan, relance, Manifeste).

Qdrant est en mémoire, les embeddings et MediaWiki sont des doublures, aucune
connexion réseau.
"""

from dataclasses import replace
from pathlib import Path

import pytest
from articles_fixtures import ALL_ARTICLES, VALMOREZE, VALMORIANE
from doubles import LexicalEmbedder, ScriptedGenerator
from fake_mediawiki import FakeCategory, FakeMediaWiki, FakePage

from rag_provence.cli import main
from rag_provence.config import Settings
from rag_provence.corpus.__main__ import main as corpus_main
from rag_provence.corpus.manifest import Manifest, ManifestEntry, write_manifest
from rag_provence.corpus.storage import save_article
from rag_provence.pipeline import Rag
from rag_provence.store import create_memory_client


def make_rag() -> Rag:
    return Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=replace(Settings(), embedding_model="modele-a", reranking_enabled=False),
        qdrant_client=create_memory_client(),
    )


def save_all(directory: Path) -> None:
    for article in ALL_ARTICLES:
        save_article(directory, article)


def test_indexer_affiche_la_progression_puis_le_bilan_avec_la_duree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path)

    code = main(["indexer", "--donnees", str(tmp_path)], rag=make_rag())

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    progress = [line for line in lines if line.startswith("Progression")]
    assert progress
    assert f"{len(ALL_ARTICLES)}/{len(ALL_ARTICLES)} articles" in progress[-1]
    summary = next(line for line in lines if line.startswith("Ingestion terminée"))
    assert f"{len(ALL_ARTICLES)} articles indexés" in summary
    assert "Passages" in summary
    assert "durée" in summary


def test_indexer_relance_dit_que_l_index_n_a_pas_change(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path)
    rag = make_rag()
    main(["indexer", "--donnees", str(tmp_path)], rag=rag)
    first = capsys.readouterr().out
    assert "L'index n'a pas changé" not in first

    code = main(["indexer", "--donnees", str(tmp_path)], rag=rag)

    second = capsys.readouterr().out
    assert code == 0
    assert "L'index n'a pas changé" in second
    assert "0 calculés" in second


def test_reindexer_recalcule_tout_et_ne_dit_pas_que_l_index_est_inchange(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path)
    rag = make_rag()
    main(["indexer", "--donnees", str(tmp_path)], rag=rag)
    capsys.readouterr()

    code = main(["indexer", "--donnees", str(tmp_path), "--reindexer"], rag=rag)

    output = capsys.readouterr().out
    assert code == 0
    assert "Réindexation" in output
    assert "L'index n'a pas changé" not in output


def test_indexer_avec_le_manifeste_n_indexe_que_les_articles_listes_et_signale_les_manquants(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path / "data")
    manifest = Manifest(
        root="Catégorie:Test",
        max_depth=0,
        max_articles=10,
        min_length=0,
        entries=(
            ManifestEntry(VALMORIANE.title, VALMORIANE.page_id, VALMORIANE.revision_id),
            ManifestEntry("Article jamais téléchargé", 123, 456),
            ManifestEntry(
                VALMOREZE.title, VALMOREZE.page_id, VALMOREZE.revision_id + 1
            ),
        ),
    )
    write_manifest(manifest, tmp_path / "manifeste.json")

    code = main(
        [
            "indexer",
            "--donnees",
            str(tmp_path / "data"),
            "--manifeste",
            str(tmp_path / "manifeste.json"),
        ],
        rag=make_rag(),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "1 article indexé," in captured.out
    assert "Article jamais téléchargé" in captured.err
    assert VALMOREZE.title in captured.err
    assert "hors Manifeste" in captured.out


def test_un_manifeste_illisible_est_signale_en_francais(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save_all(tmp_path / "data")
    (tmp_path / "manifeste.json").write_text("pas du json", encoding="utf-8")

    code = main(
        [
            "indexer",
            "--donnees",
            str(tmp_path / "data"),
            "--manifeste",
            str(tmp_path / "manifeste.json"),
        ],
        rag=make_rag(),
    )

    assert code == 1
    assert "Manifeste illisible" in capsys.readouterr().err


def test_telecharger_puis_indexer_deux_fois_ne_retelecharge_ni_ne_recalcule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wiki = FakeMediaWiki(
        [
            FakePage(
                "Valmoriane",
                900001,
                7100001,
                text="Valmoriane est un village.\n\n== Histoire ==\nFondé en 1187.\n" * 3,
            ),
            FakePage(
                "Valmorèze",
                900002,
                7100002,
                text="Valmorèze est un village.\n\n== Histoire ==\nFondé en 1342.\n" * 3,
            ),
        ],
        {"Catégorie:Test": FakeCategory([], [900001, 900002])},
    )
    manifest_path = tmp_path / "manifeste.json"
    data = tmp_path / "data"
    corpus_main(
        ["construire", "--racine", "Catégorie:Test", "--manifeste", str(manifest_path)],
        environ={},
        api=wiki,
    )
    corpus_main(
        ["telecharger", "--manifeste", str(manifest_path), "--donnees", str(data)],
        environ={},
        api=wiki,
    )
    rag = make_rag()
    arguments = ["indexer", "--donnees", str(data), "--manifeste", str(manifest_path)]
    assert main(arguments, rag=rag) == 0
    capsys.readouterr()
    requests_before = len(wiki.requests)

    corpus_main(
        ["telecharger", "--manifeste", str(manifest_path), "--donnees", str(data)],
        environ={},
        api=wiki,
    )
    assert main(arguments, rag=rag) == 0

    assert "L'index n'a pas changé" in capsys.readouterr().out
    # La relance du téléchargement ne redemande aucun texte déjà présent.
    assert not any(
        "extracts" in request.get("prop", "")
        for request in wiki.requests[requests_before:]
    )
