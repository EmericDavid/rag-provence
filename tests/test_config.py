from urllib.parse import urlsplit

import pytest

from rag_provence.config import Settings, load_settings


def test_les_modeles_par_defaut_sont_ceux_de_la_demonstration() -> None:
    settings = load_settings({})

    assert settings.llm_model == "ministral-3:8b"
    assert settings.embedding_model == "qwen3-embedding:0.6b"
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.reranker_device == "cpu"
    assert settings.reranking_enabled is True


def test_le_contexte_du_llm_est_fixe_au_dela_du_defaut_d_ollama() -> None:
    ollama_default_context_tokens = 4096

    assert load_settings({}).llm_context_tokens > ollama_default_context_tokens


def test_aucun_seuil_de_refus_n_est_fixe_avant_calibration() -> None:
    assert load_settings({}).min_relevance_score is None


def test_une_variable_d_environnement_remplace_un_reglage_texte() -> None:
    settings = load_settings({"RAG_EMBEDDING_MODEL": "qwen3-embedding:4b"})

    assert settings.embedding_model == "qwen3-embedding:4b"


def test_une_variable_d_environnement_remplace_un_reglage_booleen_et_entier() -> None:
    settings = load_settings(
        {"RAG_RERANKING_ENABLED": "false", "RAG_RERANKING_KEEP": "3"}
    )

    assert settings.reranking_enabled is False
    assert settings.reranking_keep == 3


def test_une_variable_d_environnement_peut_fixer_le_seuil_de_refus() -> None:
    settings = load_settings({"RAG_MIN_RELEVANCE_SCORE": "0.35"})

    assert settings.min_relevance_score == pytest.approx(0.35)


def test_chaque_reglage_numerique_est_lu_comme_un_nombre() -> None:
    settings = load_settings(
        {
            "RAG_LLM_CONTEXT_TOKENS": "16384",
            "RAG_PASSAGE_MAX_CHARS": "2000",
            "RAG_PASSAGE_OVERLAP_CHARS": "100",
            "RAG_RETRIEVAL_CANDIDATES": "30",
            "RAG_RERANKING_KEEP": "4",
        }
    )

    assert settings.llm_context_tokens == 16384
    assert settings.passage_max_chars == 2000
    assert settings.passage_overlap_chars == 100
    assert settings.retrieval_candidates == 30
    assert settings.reranking_keep == 4


def test_le_peripherique_du_reranker_peut_etre_remplace() -> None:
    assert load_settings({"RAG_RERANKER_DEVICE": "cuda"}).reranker_device == "cuda"


def test_une_valeur_entiere_invalide_est_refusee_en_francais_avec_le_nom_du_reglage() -> (
    None
):
    with pytest.raises(ValueError, match=r"RAG_RERANKING_KEEP : attendu un entier"):
        load_settings({"RAG_RERANKING_KEEP": "beaucoup"})


def test_un_booleen_invalide_est_refuse_avec_le_nom_du_reglage() -> None:
    with pytest.raises(ValueError, match="RAG_RERANKING_ENABLED"):
        load_settings({"RAG_RERANKING_ENABLED": "peut-etre"})


def test_le_peripherique_du_reranker_n_accepte_que_cpu_ou_cuda() -> None:
    with pytest.raises(ValueError, match=r"RAG_RERANKER_DEVICE : attendu cpu ou cuda"):
        load_settings({"RAG_RERANKER_DEVICE": "tpu"})


def test_un_chevauchement_egal_ou_superieur_a_la_taille_est_refuse() -> None:
    with pytest.raises(ValueError, match="chevauchement"):
        load_settings({"RAG_PASSAGE_OVERLAP_CHARS": "1500"})


def test_garder_plus_de_passages_que_de_candidats_est_refuse() -> None:
    with pytest.raises(ValueError, match="RAG_RERANKING_KEEP"):
        load_settings({"RAG_RERANKING_KEEP": "25"})


def test_les_reglages_par_defaut_sont_coherents() -> None:
    settings = load_settings({})

    assert 0 <= settings.passage_overlap_chars < settings.passage_max_chars
    assert 1 <= settings.reranking_keep <= settings.retrieval_candidates


@pytest.mark.parametrize(
    ("reglage", "port"), [("ollama_url", 11434), ("qdrant_url", 6333)]
)
def test_les_services_locaux_sont_joints_par_la_boucle_ipv4(
    reglage: str, port: int
) -> None:
    # Sous Windows, « localhost » essaie d'abord ::1, où les services n'écoutent
    # pas : chaque nouvelle connexion attend avant de passer à 127.0.0.1.
    url = urlsplit(getattr(load_settings({}), reglage))

    assert (url.hostname, url.port) == ("127.0.0.1", port)


def test_une_variable_d_environnement_remplace_l_adresse_d_un_service() -> None:
    settings = load_settings(
        {
            "RAG_OLLAMA_URL": "http://localhost:11500",
            "RAG_QDRANT_URL": "http://qdrant.test:6334",
        }
    )

    assert settings.ollama_url == "http://localhost:11500"
    assert settings.qdrant_url == "http://qdrant.test:6334"


def test_les_reglages_sont_immuables() -> None:
    settings: Settings = load_settings({})

    with pytest.raises(AttributeError):
        settings.llm_model = "autre"  # type: ignore[misc]


def test_la_generation_est_deterministe_par_defaut() -> None:
    settings = load_settings({})

    assert settings.llm_temperature == 0.0
    assert isinstance(settings.llm_seed, int)


def test_la_temperature_et_la_graine_se_reglent_par_l_environnement() -> None:
    settings = load_settings({"RAG_LLM_TEMPERATURE": "0.3", "RAG_LLM_SEED": "7"})

    assert settings.llm_temperature == 0.3
    assert settings.llm_seed == 7


def test_le_lot_d_embeddings_se_regle_par_l_environnement_et_reste_positif() -> None:
    assert load_settings({"RAG_EMBEDDING_BATCH_SIZE": "8"}).embedding_batch_size == 8

    with pytest.raises(ValueError, match="RAG_EMBEDDING_BATCH_SIZE"):
        load_settings({"RAG_EMBEDDING_BATCH_SIZE": "0"})
