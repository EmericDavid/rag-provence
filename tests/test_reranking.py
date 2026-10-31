"""Seam 1 : le reranking dans le pipeline de réponse.

Qdrant est en mémoire ; embeddings, génération et reranker sont des doublures
déterministes. Le reranker de test inverse l'ordre de la recherche : l'ordre des
Passages fournis au générateur dit donc sans ambiguïté qui a décidé.
"""

from dataclasses import dataclass, replace
from typing import Any

import pytest
from articles_fixtures import ALL_ARTICLES
from doubles import LexicalEmbedder, ScriptedGenerator
from reranker_doubles import ReversingReranker

from rag_provence.config import Settings
from rag_provence.passages import Passage
from rag_provence.pipeline import REFUSAL_MESSAGE, Completed, Rag

QUESTION = "Quand le village de Valmoriane a-t-il été fondé ?"
CANDIDATES = 8


@dataclass
class Harness:
    rag: Rag
    generator: ScriptedGenerator
    reranker: ReversingReranker

    def passages_given_to_generator(self, question: str = QUESTION) -> list[Passage]:
        self.generator.calls.clear()
        self.rag.ask(question)
        assert len(self.generator.calls) == 1
        return self.generator.calls[0][1]


def make_harness(reply: str = "Réponse de test [1].", **overrides: Any) -> Harness:
    values: dict[str, Any] = {
        "retrieval_candidates": CANDIDATES,
        "reranking_keep": CANDIDATES,
        "reranking_enabled": True,
    }
    values.update(overrides)
    generator = ScriptedGenerator(reply)
    reranker = ReversingReranker()
    rag = Rag(
        embedder=LexicalEmbedder(),
        generator=generator,
        settings=replace(Settings(), **values),
        reranker=reranker,
    )
    rag.ingest(ALL_ARTICLES)
    return Harness(rag, generator, reranker)


def search_order() -> list[Passage]:
    """Ordre de la recherche seule, sans reranking."""
    harness = make_harness(reranking_enabled=False)
    return harness.passages_given_to_generator()


def test_les_passages_fournis_au_generateur_suivent_l_ordre_du_reranker() -> None:
    by_search = search_order()
    assert len(by_search) == CANDIDATES

    given = make_harness().passages_given_to_generator()

    assert given == list(reversed(by_search))


def test_le_reranker_recoit_la_question_et_tous_les_candidats_dans_l_ordre_de_la_recherche() -> (
    None
):
    harness = make_harness()
    harness.passages_given_to_generator()

    assert harness.reranker.calls == [(QUESTION, search_order())]


def test_le_reranker_choisit_parmi_tous_les_candidats_et_seuls_les_mieux_classes_sont_gardes() -> (
    None
):
    by_search = search_order()
    keep = 3

    given = make_harness(reranking_keep=keep).passages_given_to_generator()

    # Les trois derniers candidats de la recherche, que le reranker place en tête.
    assert given == list(reversed(by_search))[:keep]
    assert set(given).isdisjoint(by_search[: CANDIDATES - keep])


def test_reranking_desactive_l_ordre_de_la_recherche_est_conserve_et_le_reranker_n_est_pas_appele() -> (
    None
):
    by_search = search_order()
    keep = 3

    harness = make_harness(reranking_enabled=False, reranking_keep=keep)
    given = harness.passages_given_to_generator()

    assert given == by_search[:keep]
    assert harness.reranker.calls == []


def test_les_sources_citees_suivent_l_ordre_du_reranker() -> None:
    by_search = search_order()
    harness = make_harness(reply="Premier [1], deuxième [2].", reranking_keep=3)

    answer = harness.rag.ask(QUESTION)

    best = list(reversed(by_search))[:2]
    assert [
        (s.number, s.article_title, s.section_title) for s in answer.sources
    ] == [
        (1, best[0].article_title, best[0].section_title),
        (2, best[1].article_title, best[1].section_title),
    ]
    # Le Passage cité en [1] n'est plus celui que la recherche avait mis en tête.
    assert best[0] != by_search[0]


def test_la_reponse_en_flux_suit_aussi_l_ordre_du_reranker() -> None:
    by_search = search_order()
    harness = make_harness(reranking_keep=3)

    events = list(harness.rag.ask_stream(QUESTION))

    assert isinstance(events[-1], Completed)
    assert harness.generator.calls[0][1] == list(reversed(by_search))[:3]


def test_une_question_refusee_n_appelle_ni_le_reranker_ni_le_generateur() -> None:
    harness = make_harness(min_relevance_score=0.99)

    answer = harness.rag.ask(QUESTION)

    assert answer.text == REFUSAL_MESSAGE
    assert answer.refused
    assert harness.reranker.calls == []
    assert harness.generator.calls == []


def test_un_reranker_est_exige_quand_le_reranking_est_active() -> None:
    with pytest.raises(ValueError, match="RAG_RERANKING_ENABLED"):
        Rag(
            embedder=LexicalEmbedder(),
            generator=ScriptedGenerator(),
            settings=replace(Settings(), reranking_enabled=True),
        )


def test_aucun_reranker_n_est_exige_quand_le_reranking_est_desactive() -> None:
    rag = Rag(
        embedder=LexicalEmbedder(),
        generator=ScriptedGenerator(),
        settings=replace(Settings(), reranking_enabled=False),
    )

    assert rag.settings.reranking_enabled is False
