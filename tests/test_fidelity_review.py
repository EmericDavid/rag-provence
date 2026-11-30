"""Relecture de fidélité : seam 1, doublures déterministes."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE
from doubles import LexicalEmbedder, ScriptedGenerator
from reranker_doubles import ReversingReranker

from rag_provence.cli import main
from rag_provence.config import Settings
from rag_provence.pipeline import REFUSAL_MESSAGE, Rag

REPLY = "Le village de Valmoriane a été fondé au Moyen Âge [1]."
LABELS = (
    "Fidèle aux sources citées",
    "Sources citées correctes",
    "Répond à la question",
)


def make_rag(reply: str = REPLY) -> tuple[Rag, ScriptedGenerator]:
    settings = replace(
        Settings(), retrieval_candidates=100, reranking_keep=2, reranking_enabled=True
    )
    generator = ScriptedGenerator(reply)
    rag = Rag(
        embedder=LexicalEmbedder(),
        generator=generator,
        settings=settings,
        reranker=ReversingReranker(),
    )
    rag.ingest(ALL_ARTICLES)
    return rag, generator


def write_questions(path: Path, answerable: int = 6) -> Path:
    questions = [
        {
            "id": f"Q{n:02d}",
            "question": f"Question {n} sur Valmoriane ?",
            "type": "fait_precis",
            "articles_reference": [
                {"titre": "t", "page_id": VALMORIANE.page_id, "revision_id": 1}
            ],
            "validee_par_auteur": True,
        }
        for n in range(1, answerable + 1)
    ]
    questions.append(
        {
            "id": "Q90",
            "question": "Quel est le prix du pain à Valmoriane ?",
            "type": "sans_reponse",
            "articles_reference": [],
            "validee_par_auteur": True,
        }
    )
    questions.append(
        {
            "id": "Q91",
            "question": "Question non validée ?",
            "type": "fait_precis",
            "articles_reference": [
                {"titre": "t", "page_id": VALMORIANE.page_id, "revision_id": 1}
            ],
            "validee_par_auteur": False,
        }
    )
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return path


def prepare(
    tmp_path: Path, rag: Rag, name: str = "relecture.md", extra: list[str] | None = None
) -> str:
    output = tmp_path / name
    code = main(
        [
            "preparer-relecture",
            "--questions", str(write_questions(tmp_path / "q.json")),
            "--sortie", str(output),
            "--taille", "3",
            *(extra or []),
        ],
        settings=rag.settings,
        rag=rag,
    )
    assert code == 0
    return output.read_text(encoding="utf-8")


def sections(text: str) -> list[str]:
    return [line[4:].split()[0] for line in text.splitlines() if line.startswith("### ")]


def fill(text: str, verdicts: dict[str, tuple[str, str, str]]) -> str:
    """Simule l'auteur : remplit les trois champs de chaque question donnée."""
    lines = text.splitlines()
    current = ""
    for index, line in enumerate(lines):
        if line.startswith("### "):
            current = line[4:].split()[0]
        for position, label in enumerate(LABELS):
            if current in verdicts and line.startswith(f"- {label} :"):
                lines[index] = f"- {label} : {verdicts[current][position]}"
    return "\n".join(lines) + "\n"


def test_le_fichier_contient_le_tirage_et_toutes_les_questions_sans_reponse(
    tmp_path: Path,
) -> None:
    rag, _ = make_rag()

    text = prepare(tmp_path, rag)

    ids = sections(text)
    assert len(ids) == 4
    assert ids[-1] == "Q90"
    assert "Q91" not in ids
    assert set(ids[:-1]) <= {f"Q{n:02d}" for n in range(1, 7)}


def test_le_tirage_est_reproductible_avec_la_graine_consignee(tmp_path: Path) -> None:
    rag, _ = make_rag()

    first = prepare(tmp_path, rag, "a.md", ["--graine", "7"])
    second = prepare(tmp_path, rag, "b.md", ["--graine", "7"])

    assert sections(first) == sections(second)
    assert "Graine du tirage : 7" in first


def test_une_autre_graine_peut_donner_un_autre_tirage(tmp_path: Path) -> None:
    rag, _ = make_rag()

    draws = {
        tuple(sections(prepare(tmp_path, rag, f"{seed}.md", ["--graine", str(seed)])))
        for seed in range(10)
    }

    assert len(draws) > 1


def test_chaque_entree_porte_la_reponse_les_sources_et_les_passages_fournis(
    tmp_path: Path,
) -> None:
    rag, generator = make_rag()

    text = prepare(tmp_path, rag)

    assert "Question 1" in text or "Question 2" in text or "Question 3" in text
    assert "> Le village de Valmoriane a été fondé au Moyen Âge [1]." in text
    passage = generator.calls[0][1][0]
    assert f"[1] {passage.article_title} > {passage.section_title}" in text
    assert f"oldid={passage.revision_id}" in text
    provided = text.split("Passages fournis", 1)[1]
    assert passage.text.splitlines()[0] in provided


def test_la_question_sans_reponse_consigne_son_refus(tmp_path: Path) -> None:
    rag, _ = make_rag(REFUSAL_MESSAGE)

    text = prepare(tmp_path, rag)

    assert text.count(f"> {REFUSAL_MESSAGE}") == 4


def test_les_trois_champs_sont_vides_et_aucun_verdict_n_est_rempli(
    tmp_path: Path,
) -> None:
    rag, _ = make_rag()

    text = prepare(tmp_path, rag)

    for label in LABELS:
        empty = [line for line in text.splitlines() if line.startswith(f"- {label} :")]
        assert len(empty) == 4
        assert all(line.rstrip() == f"- {label} :" for line in empty)


def test_la_generation_utilise_les_reglages_figes(tmp_path: Path) -> None:
    rag, _ = make_rag()

    text = prepare(tmp_path, rag)

    assert "Température : 0.0" in text
    assert "Graine de génération : 42" in text
    assert "Graine du tirage : 42" in text


def test_la_commande_compter_affiche_des_comptes_bruts_sans_pourcentage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rag, _ = make_rag()
    text = prepare(tmp_path, rag)
    ids = sections(text)
    filled = fill(
        text,
        {
            ids[0]: ("oui", "oui", "oui"),
            ids[1]: ("oui", "non", "oui"),
            ids[2]: ("non", "oui", "oui"),
            "Q90": ("oui", "oui", "non"),
        },
    )
    path = tmp_path / "rempli.md"
    path.write_text(filled, encoding="utf-8")

    code = main(["compter-relecture", str(path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "fidèle aux sources citées : 2 sur 3" in out
    assert "sources citées correctes : 2 sur 3" in out
    assert "répond à la question : 3 sur 3" in out
    assert "1 sur 1" in out
    assert "%" not in out


def test_les_champs_non_remplis_sont_signales_et_ne_comptent_pas_comme_oui(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rag, _ = make_rag()
    text = prepare(tmp_path, rag)
    path = tmp_path / "vide.md"
    path.write_text(text, encoding="utf-8")

    code = main(["compter-relecture", str(path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "0 sur 3" in out
    assert "non renseigné" in out


def count_filled(tmp_path: Path, edit: Callable[[str], str]) -> int:
    """Remplit tout à « oui », applique la retouche, puis lance le comptage."""
    rag, _ = make_rag()
    text = prepare(tmp_path, rag)
    filled = fill(text, {qid: ("oui", "oui", "oui") for qid in sections(text)})
    path = tmp_path / "retouche.md"
    path.write_text(edit(filled), encoding="utf-8")
    return main(["compter-relecture", str(path)])


def test_les_puces_reecrites_par_un_editeur_markdown_sont_comptees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = count_filled(tmp_path, lambda text: text.replace("\n- ", "\n* "))

    out = capsys.readouterr().out
    assert code == 0
    assert "fidèle aux sources citées : 3 sur 3" in out
    assert "non renseigné" not in out


def test_un_champ_de_verdict_introuvable_est_signale_non_renseigne(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = count_filled(
        tmp_path, lambda text: text.replace("- Répond à la question : oui", "", 1)
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "répond à la question : 2 sur 3 (1 non renseigné)" in out


def test_un_champ_de_verdict_en_double_est_refuse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    line = "- Répond à la question : oui"

    code = count_filled(
        tmp_path, lambda text: text.replace(line, f"{line}\n{line}", 1)
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "en double" in captured.err
    assert "sur 3" not in captured.out


@pytest.mark.parametrize("bullet", ["-", "*"])
def test_un_fichier_deja_rempli_n_est_pas_ecrase(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bullet: str
) -> None:
    rag, _ = make_rag()
    text = prepare(tmp_path, rag)
    filled = fill(text, {sections(text)[0]: ("oui", "", "")}).replace(
        "\n- ", f"\n{bullet} "
    )
    path = tmp_path / "relecture.md"
    path.write_text(filled, encoding="utf-8")

    code = main(
        [
            "preparer-relecture",
            "--questions", str(tmp_path / "q.json"),
            "--sortie", str(path),
            "--taille", "3",
        ],
        settings=rag.settings,
        rag=rag,
    )

    assert code == 1
    assert "--sortie" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == filled


def test_un_fichier_encore_vide_peut_etre_regenere(tmp_path: Path) -> None:
    rag, _ = make_rag()

    first = prepare(tmp_path, rag)

    assert prepare(tmp_path, rag) == first


def test_une_valeur_autre_que_oui_ou_non_est_refusee(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rag, _ = make_rag()
    text = prepare(tmp_path, rag)
    ids = sections(text)
    path = tmp_path / "faux.md"
    path.write_text(fill(text, {ids[0]: ("peut-être", "oui", "oui")}), encoding="utf-8")

    code = main(["compter-relecture", str(path)])

    assert code == 1
    assert ids[0] in capsys.readouterr().err
