"""Seam 2 : hit@k et MRR, vérifiés par des cas calculés à la main.

Les Passages retournés sont désignés par l'identifiant de page de leur article.
Un Passage est correct s'il provient d'un Article de référence.
"""

import pytest

from rag_provence.metrics import QuestionResult, hit_at_k, mean_reciprocal_rank


def test_hit_at_k_vaut_1_quand_le_bon_article_est_en_premiere_position() -> None:
    results = [QuestionResult(returned_page_ids=(7, 8, 9), reference_page_ids=frozenset({7}))]

    assert hit_at_k(results, k=3) == 1.0


def test_hit_at_k_vaut_1_quand_le_bon_article_est_en_k_ieme_position() -> None:
    # Le bon article (3) est au rang 3, et k vaut 3.
    results = [QuestionResult(returned_page_ids=(1, 2, 3, 4), reference_page_ids=frozenset({3}))]

    assert hit_at_k(results, k=3) == 1.0


def test_hit_at_k_vaut_0_quand_le_bon_article_est_juste_hors_des_k_premiers() -> None:
    # Le bon article (4) est au rang 4, et k vaut 3.
    results = [QuestionResult(returned_page_ids=(1, 2, 3, 4), reference_page_ids=frozenset({4}))]

    assert hit_at_k(results, k=3) == 0.0


def test_hit_at_k_vaut_0_quand_le_bon_article_est_absent() -> None:
    results = [QuestionResult(returned_page_ids=(1, 2, 3), reference_page_ids=frozenset({99}))]

    assert hit_at_k(results, k=3) == 0.0


def test_hit_at_k_accepte_n_importe_lequel_des_articles_de_reference() -> None:
    # Références 5 et 6 : seul 6 est retourné, au rang 2.
    results = [QuestionResult(returned_page_ids=(1, 6, 3), reference_page_ids=frozenset({5, 6}))]

    assert hit_at_k(results, k=2) == 1.0


def test_hit_at_k_compte_les_passages_sans_dedoublonner_par_article() -> None:
    # Trois Passages du même article 1 occupent les rangs 1 à 3 : le bon
    # article (2) est au rang 4, donc hors des 3 premiers Passages.
    results = [QuestionResult(returned_page_ids=(1, 1, 1, 2), reference_page_ids=frozenset({2}))]

    assert hit_at_k(results, k=3) == 0.0
    assert hit_at_k(results, k=4) == 1.0


def test_hit_at_k_est_la_moyenne_des_questions() -> None:
    # Question A : touchée (1). Question B : ratée (0). Question C : touchée (1).
    # Moyenne : (1 + 0 + 1) / 3.
    results = [
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({1})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({9})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({2})),
    ]

    assert hit_at_k(results, k=2) == 2 / 3


def test_mrr_vaut_1_quand_le_bon_article_est_en_premiere_position() -> None:
    results = [QuestionResult(returned_page_ids=(7, 8, 9), reference_page_ids=frozenset({7}))]

    assert mean_reciprocal_rank(results) == 1.0


def test_mrr_est_l_inverse_du_rang_du_bon_article() -> None:
    # Le bon article (3) est au rang 3 : 1/3.
    results = [QuestionResult(returned_page_ids=(1, 2, 3, 4), reference_page_ids=frozenset({3}))]

    assert mean_reciprocal_rank(results) == pytest.approx(1 / 3)


def test_mrr_vaut_0_quand_le_bon_article_est_absent() -> None:
    results = [QuestionResult(returned_page_ids=(1, 2, 3), reference_page_ids=frozenset({99}))]

    assert mean_reciprocal_rank(results) == 0.0


def test_mrr_utilise_le_premier_passage_correct_parmi_plusieurs_articles_de_reference() -> None:
    # Références 5 et 6 : 6 est au rang 2, 5 au rang 3. Le premier compte : 1/2.
    results = [QuestionResult(returned_page_ids=(1, 6, 5), reference_page_ids=frozenset({5, 6}))]

    assert mean_reciprocal_rank(results) == 0.5


def test_mrr_compte_les_passages_sans_dedoublonner_par_article() -> None:
    # Deux Passages de l'article 1 occupent les rangs 1 et 2 : le bon
    # article (2) est au rang 3, donc 1/3 et non 1/2.
    results = [QuestionResult(returned_page_ids=(1, 1, 2), reference_page_ids=frozenset({2}))]

    assert mean_reciprocal_rank(results) == pytest.approx(1 / 3)


def test_mrr_utilise_le_premier_passage_quand_un_meme_article_revient() -> None:
    # Le bon article (6) revient aux rangs 2 et 3. Le premier compte : 1/2.
    results = [QuestionResult(returned_page_ids=(1, 6, 6), reference_page_ids=frozenset({6}))]

    assert mean_reciprocal_rank(results) == 0.5


def test_mrr_est_la_moyenne_des_questions() -> None:
    # Rangs 1, 2 et absent : (1 + 1/2 + 0) / 3 = 0,5.
    results = [
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({1})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({2})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({9})),
    ]

    assert mean_reciprocal_rank(results) == 0.5


def test_les_questions_sans_reponse_sont_exclues_de_hit_at_k() -> None:
    # Une question touchée (1) et une Question sans réponse (sans Article de
    # référence) : la moyenne vaut 1 / 1, et non 1 / 2.
    results = [
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({1})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=None),
    ]

    assert hit_at_k(results, k=2) == 1.0


def test_les_questions_sans_reponse_sont_exclues_du_mrr() -> None:
    # Rangs 1 et 2, plus une Question sans réponse : (1 + 1/2) / 2 = 0,75.
    results = [
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({1})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset({2})),
        QuestionResult(returned_page_ids=(1, 2), reference_page_ids=None),
    ]

    assert mean_reciprocal_rank(results) == 0.75


def test_un_jeu_vide_est_refuse_avec_un_message_clair() -> None:
    with pytest.raises(ValueError, match="Aucune question évaluable"):
        hit_at_k([], k=3)
    with pytest.raises(ValueError, match="Aucune question évaluable"):
        mean_reciprocal_rank([])


def test_un_jeu_de_questions_sans_reponse_uniquement_est_refuse() -> None:
    results = [QuestionResult(returned_page_ids=(1, 2), reference_page_ids=None)]

    with pytest.raises(ValueError, match="Aucune question évaluable"):
        hit_at_k(results, k=3)
    with pytest.raises(ValueError, match="Aucune question évaluable"):
        mean_reciprocal_rank(results)


def test_une_question_evaluable_sans_article_de_reference_est_refusee() -> None:
    # Un ensemble vide fausserait la moyenne en comptant un échec certain :
    # une Question sans réponse se note None, pas frozenset().
    results = [QuestionResult(returned_page_ids=(1, 2), reference_page_ids=frozenset())]

    with pytest.raises(ValueError, match="Article de référence"):
        hit_at_k(results, k=3)
    with pytest.raises(ValueError, match="Article de référence"):
        mean_reciprocal_rank(results)


@pytest.mark.parametrize("k", [0, -1])
def test_k_doit_etre_un_entier_strictement_positif(k: int) -> None:
    results = [QuestionResult(returned_page_ids=(1,), reference_page_ids=frozenset({1}))]

    with pytest.raises(ValueError, match="k doit être un entier strictement positif"):
        hit_at_k(results, k=k)
