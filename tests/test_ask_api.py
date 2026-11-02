"""Seam 1 : l'API de bout en bout (ingestion puis question).

Qdrant est en mémoire ; les embeddings et la génération sont des doublures
déterministes (tests/doubles.py). Les articles viennent de tests/articles_fixtures.py.
"""

from dataclasses import dataclass, replace
from typing import Any

import pytest
from articles_fixtures import ALL_ARTICLES, VALMORIANE, VALMORIANE_HISTOIRE, VALMOREZE
from doubles import LexicalEmbedder, ScriptedGenerator
from fastapi.testclient import TestClient

from rag_provence.api import create_app
from rag_provence.config import Settings
from rag_provence.passages import Passage
from rag_provence.pipeline import Rag

QUESTION_FONDATION = "Quand le village de Valmoriane a-t-il été fondé ?"


@dataclass
class Harness:
    rag: Rag
    client: TestClient
    generator: ScriptedGenerator
    embedder: LexicalEmbedder

    def ask(self, question: str) -> dict[str, Any]:
        response = self.client.post("/ask", json={"question": question})
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        return body

    def passages_given_to_generator(self, question: str) -> list[Passage]:
        self.generator.calls.clear()
        self.ask(question)
        assert len(self.generator.calls) == 1
        return self.generator.calls[0][1]


def make_harness(reply: str = "Réponse de test [1].", **overrides: Any) -> Harness:
    # Tous les passages de la fixture restent candidats et gardés, sauf demande contraire.
    values: dict[str, Any] = {
        "retrieval_candidates": 100,
        "reranking_keep": 100,
        "reranking_enabled": False,
    }
    values.update(overrides)
    settings = replace(Settings(), **values)
    embedder = LexicalEmbedder()
    generator = ScriptedGenerator(reply)
    rag = Rag(embedder=embedder, generator=generator, settings=settings)
    rag.ingest(ALL_ARTICLES)
    return Harness(rag, TestClient(create_app(rag)), generator, embedder)


def test_une_section_courte_reste_entiere_avec_titre_d_article_et_de_section() -> None:
    harness = make_harness()

    passages = harness.passages_given_to_generator("Où se trouve Valmorèze ?")

    geographie = [
        p
        for p in passages
        if p.article_title == "Valmorèze" and p.section_title == "Géographie"
    ]
    assert len(geographie) == 1
    assert geographie[0].revision_id == VALMOREZE.revision_id
    assert geographie[0].text == (
        "La commune s'étend sur un plateau boisé, au nord de la vallée voisine. "
        "La rivière de l'Escarelle marque sa limite méridionale."
    )
    assert geographie[0].indexed_text.startswith("Valmorèze > Géographie\n")


def test_une_section_longue_est_coupee_avec_chevauchement_selon_la_configuration() -> (
    None
):
    max_chars, overlap_chars = 400, 80
    harness = make_harness(
        passage_max_chars=max_chars, passage_overlap_chars=overlap_chars
    )

    passages = harness.passages_given_to_generator(QUESTION_FONDATION)

    histoire = [
        p
        for p in passages
        if p.article_title == "Valmoriane" and p.section_title == "Histoire"
    ]
    assert len(histoire) > 1
    assert all(len(p.text) <= max_chars for p in histoire)
    assert all(p.indexed_text.startswith("Valmoriane > Histoire\n") for p in histoire)
    # Chaque Passage est un extrait continu de la section ; classés par position,
    # ils se chevauchent d'au plus la valeur configurée et couvrent toute la section.
    placed = sorted((VALMORIANE_HISTOIRE.index(p.text), p.text) for p in histoire)
    assert placed[0][0] == 0
    for (start, text), (next_start, _) in zip(placed, placed[1:], strict=False):
        overlap = start + len(text) - next_start
        assert 0 < overlap <= overlap_chars
    last_start, last_text = placed[-1]
    assert last_start + len(last_text) == len(VALMORIANE_HISTOIRE)


def test_un_chevauchement_nul_est_accepte() -> None:
    harness = make_harness(passage_max_chars=300, passage_overlap_chars=0)

    passages = harness.passages_given_to_generator(QUESTION_FONDATION)

    histoire = [
        p
        for p in passages
        if p.article_title == "Valmoriane" and p.section_title == "Histoire"
    ]
    assert all(len(p.text) <= 300 for p in histoire)
    assert " ".join(p.text for p in sorted(histoire, key=lambda p: VALMORIANE_HISTOIRE.index(p.text))) == VALMORIANE_HISTOIRE


def test_la_taille_maximale_vient_de_la_configuration() -> None:
    harness = make_harness(passage_max_chars=1000, passage_overlap_chars=100)

    passages = harness.passages_given_to_generator(QUESTION_FONDATION)

    histoire = [
        p
        for p in passages
        if p.article_title == "Valmoriane" and p.section_title == "Histoire"
    ]
    assert 1 < len(histoire) < 4
    assert max(len(p.text) for p in histoire) > 400


def test_une_sous_section_porte_le_titre_de_sa_section_parente() -> None:
    harness = make_harness()

    passages = harness.passages_given_to_generator("pont de la Vierge de Valmoriane")

    titles = {(p.article_title, p.section_title) for p in passages}
    assert ("Valmoriane", "Patrimoine > Pont de la Vierge") in titles
    assert ("Valmoriane", "Patrimoine > Fontaine des muletiers") in titles


def test_l_introduction_est_un_passage_a_part() -> None:
    harness = make_harness()

    passages = harness.passages_given_to_generator("Valmoriane commune imaginaire")

    titles = {(p.article_title, p.section_title) for p in passages}
    assert ("Valmoriane", "Introduction") in titles


def test_le_prefixe_distingue_deux_communes_voisines() -> None:
    harness = make_harness(passage_max_chars=150, passage_overlap_chars=20)

    passages = harness.passages_given_to_generator(QUESTION_FONDATION)

    # Les deux histoires disent « le village a été fondé » sans nommer la commune :
    # seul le préfixe titre de l'article > section place Valmoriane en tête.
    assert (passages[0].article_title, passages[0].section_title) == (
        "Valmoriane",
        "Histoire",
    )
    assert "1187" in passages[0].text


def test_les_passages_sont_fournis_du_plus_au_moins_pertinent() -> None:
    harness = make_harness()

    passages = harness.passages_given_to_generator(
        "Quand le village de Valmorèze a-t-il été fondé ?"
    )

    assert passages[0].article_title == "Valmorèze"
    assert passages[0].section_title == "Histoire"
    assert passages[0].revision_id == VALMOREZE.revision_id


def test_la_question_est_embeddee_avec_une_instruction_de_requete() -> None:
    harness = make_harness()

    harness.ask(QUESTION_FONDATION)

    assert len(harness.embedder.query_instructions) == 1
    instruction = harness.embedder.query_instructions[0]
    assert instruction is not None and instruction.strip() != ""


def test_une_source_citee_pointe_vers_le_bon_article_et_la_bonne_revision() -> None:
    harness = make_harness(reply="Le village a été fondé en 1342 [1].")

    body = harness.ask("Quand le village de Valmorèze a-t-il été fondé ?")

    assert body["refused"] is False
    assert body["answer"] == "Le village a été fondé en 1342 [1]."
    assert body["sources"] == [
        {
            "number": 1,
            "article_title": "Valmorèze",
            "section_title": "Histoire",
            "article_url": "https://fr.wikipedia.org/wiki/Valmor%C3%A8ze",
            "revision_id": 7100002,
            "permalink": (
                "https://fr.wikipedia.org/w/index.php?title=Valmor%C3%A8ze&oldid=7100002"
            ),
        }
    ]


def test_le_numero_cite_designe_le_passage_de_meme_rang_fourni_au_generateur() -> None:
    harness = make_harness(reply="Premier [1], troisième [3].")
    question = QUESTION_FONDATION

    body = harness.ask(question)

    given = harness.generator.calls[-1][1]
    assert [
        (s["number"], s["article_title"], s["section_title"], s["revision_id"])
        for s in body["sources"]
    ] == [
        (n, given[n - 1].article_title, given[n - 1].section_title, given[n - 1].revision_id)
        for n in (1, 3)
    ]


def test_un_numero_sans_passage_correspondant_n_est_jamais_une_source_citee() -> None:
    harness = make_harness(
        reply="Vrai [1], inventé [250], zéro [0], autre [101].",
        retrieval_candidates=5,
        reranking_keep=3,
    )

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1]
    for marker in ("[250]", "[0]", "[101]"):
        assert marker not in body["answer"]
    assert "[1]" in body["answer"]


def test_les_sources_citees_sont_uniques_et_classees_par_numero() -> None:
    harness = make_harness(reply="B [2], A [1], encore B [2].")

    body = harness.ask(QUESTION_FONDATION)

    assert [s["number"] for s in body["sources"]] == [1, 2]


def test_une_reponse_sans_numero_n_a_aucune_source_citee() -> None:
    harness = make_harness(reply="Je ne sais pas.")

    body = harness.ask(QUESTION_FONDATION)

    assert body["sources"] == []
    assert body["refused"] is False


# Seuil de test, fixé pour les embeddings lexicaux de doublure : la question sur la
# fondation obtient environ 0,27 et la question hors sujet environ 0,12.
SEUIL_DE_TEST = 0.2
QUESTION_HORS_CORPUS = "Quelle est la capitale de la Mongolie ?"


def test_sans_passage_atteignant_le_seuil_la_reponse_est_le_refus_sans_generation() -> (
    None
):
    harness = make_harness(min_relevance_score=SEUIL_DE_TEST)

    body = harness.ask(QUESTION_HORS_CORPUS)

    assert body["refused"] is True
    assert body["answer"] == "Je ne trouve pas la réponse à cette question dans les sources."
    assert body["sources"] == []
    assert harness.generator.calls == []


def test_un_passage_atteignant_le_seuil_permet_de_repondre() -> None:
    harness = make_harness(min_relevance_score=SEUIL_DE_TEST)

    body = harness.ask(QUESTION_FONDATION)

    assert body["refused"] is False
    assert len(harness.generator.calls) == 1
    assert body["sources"] != []


def test_sans_seuil_configure_aucun_refus_par_seuil_n_est_applique() -> None:
    harness = make_harness()

    body = harness.ask(QUESTION_HORS_CORPUS)

    assert body["refused"] is False
    assert len(harness.generator.calls) == 1


def test_un_index_vide_produit_le_refus_sans_generation() -> None:
    generator = ScriptedGenerator()
    rag = Rag(LexicalEmbedder(), generator, replace(Settings(), reranking_enabled=False))
    client = TestClient(create_app(rag))

    response = client.post("/ask", json={"question": QUESTION_FONDATION})

    assert response.json()["refused"] is True
    assert generator.calls == []


def test_une_question_vide_est_rejetee() -> None:
    harness = make_harness()

    response = harness.client.post("/ask", json={"question": ""})

    assert response.status_code == 422
    assert harness.generator.calls == []


def test_reingerer_les_memes_revisions_ne_change_pas_le_resultat() -> None:
    harness = make_harness()
    avant = harness.passages_given_to_generator(QUESTION_FONDATION)

    harness.rag.ingest(ALL_ARTICLES)
    harness.rag.ingest([VALMORIANE])
    apres = harness.passages_given_to_generator(QUESTION_FONDATION)

    assert apres == avant
    assert len(set(apres)) == len(apres)


def test_le_nombre_de_passages_fournis_est_borne_par_la_configuration() -> None:
    harness = make_harness(retrieval_candidates=10, reranking_keep=3)

    passages = harness.passages_given_to_generator(QUESTION_FONDATION)

    assert len(passages) == 3


REFUS = "Je ne trouve pas la réponse à cette question dans les sources."


@pytest.mark.parametrize(
    "reply",
    [
        f"{REFUS} [1]",
        f"  {REFUS}\n",
        REFUS.removesuffix("."),
        REFUS.upper(),
        f"{REFUS}[1][2]",
    ],
)
def test_une_phrase_de_refus_legerement_alteree_reste_un_refus_sans_source(
    reply: str,
) -> None:
    body = make_harness(reply=reply).ask(QUESTION_FONDATION)

    assert body["refused"] is True
    assert body["sources"] == []


def test_une_vraie_reponse_suivie_de_la_phrase_de_refus_n_est_pas_un_refus() -> None:
    body = make_harness(reply=f"Fondé en 1187 [1]. {REFUS}").ask(QUESTION_FONDATION)

    assert body["refused"] is False
    assert body["sources"] != []
