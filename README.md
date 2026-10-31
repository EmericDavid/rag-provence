# Assistant RAG Provence

Assistant RAG en français qui répond à des questions sur un sous-ensemble de Wikipédia FR (articles rattachés à la région administrative Provence-Alpes-Côte d'Azur, pas à la Provence historique : Nice et les Alpes-Maritimes en font partie), en citant ses sources. Le modèle tourne en local. Projet de démonstration pour un portfolio.

Le projet est en cours de construction : il n'y a pas encore de résultats mesurés.

## Développement

Prérequis : [uv](https://docs.astral.sh/uv/) et, pour la base vectorielle, Docker Desktop.

```bash
uv sync
uv run pytest
uv run mypy
```

Les tests s'exécutent sans Docker, sans Ollama et sans GPU.

Démarrer et arrêter Qdrant :

```bash
docker compose up -d
docker compose down
```

## Démonstration en ligne de commande

Elle utilise les vrais services : Ollama pour les embeddings et la génération, Qdrant en serveur. Prérequis : [Ollama](https://ollama.com/) installé, Docker Desktop lancé.

```bash
ollama pull ministral-3:8b
ollama pull qwen3-embedding:0.6b
docker compose up -d
uv sync

# Vérifier ce qui manque (modèle non téléchargé, service non démarré)
uv run python -m rag_provence verifier

# Constituer un petit Manifeste (6 articles) puis télécharger leur texte.
# Wikimedia exige un contact dans le User-Agent : adresse e-mail ou URL, passée
# par l'environnement de la commande, jamais écrite dans un fichier du dépôt.
export RAG_WIKIMEDIA_CONTACT="votre-contact"
uv run python -m rag_provence.corpus construire --racine "Catégorie:Avignon" --profondeur 0 --plafond 6 --manifeste demo/manifeste.json
uv run python -m rag_provence.corpus telecharger --manifeste demo/manifeste.json --donnees demo/data

# Indexer dans Qdrant, puis poser une question
uv run python -m rag_provence indexer --donnees demo/data
uv run python -m rag_provence demander "Pourquoi les papes se sont-ils installés à Avignon ?"
```

La réponse est suivie de ses Sources citées (article, section, Révision et lien). Quand les Passages ne suffisent pas, l'assistant répond qu'il ne trouve pas la réponse dans les sources. Pour lancer l'API et la page web : `uv run python -m rag_provence servir`, puis ouvrir http://127.0.0.1:8000/. La page affiche la réponse au fil de l'eau (route `POST /ask/stream`, événements `fragment`, puis `final` avec les Sources citées et l'indicateur de refus, ou `error` avec un message lisible). La route `POST /ask` renvoie la même réponse en une fois, et `/health` l'état des dépendances.

### Ingestion du Corpus

```bash
uv run python -m rag_provence.corpus telecharger   # textes des Révisions du Manifeste
uv run python -m rag_provence indexer --manifeste corpus/manifeste.json
```

`indexer` lit le Manifeste et les textes téléchargés (`data/`), découpe chaque article par sections, embedde les Passages par lots (`RAG_EMBEDDING_BATCH_SIZE`, 32 par défaut) et les écrit dans Qdrant. Il affiche sa progression, puis le nombre d'articles, de Passages et la durée. Il signale les articles du Manifeste dont le texte manque.

La commande est relançable : un article déjà indexé avec la même Révision, le même découpage (`RAG_PASSAGE_MAX_CHARS`, `RAG_PASSAGE_OVERLAP_CHARS`) et le même modèle d'embeddings n'est ni recalculé ni réécrit, et la commande dit « L'index n'a pas changé ». Une ingestion interrompue reprend où elle s'est arrêtée. Une nouvelle Révision ou un autre découpage ne recalcule que les articles concernés et remplace leurs anciens Passages. Les textes (`data/`) et les index (volume Docker de Qdrant) ne sont pas versionnés.

Changer le modèle d'embeddings (`RAG_EMBEDDING_MODEL`) impose de réindexer : le modèle et la dimension des vecteurs sont enregistrés dans la collection, et `indexer` refuse de les mélanger. Ajouter `--reindexer` remplace l'index.

**VRAM observée** (RTX 4070 SUPER, 12 Go, le 2026-10-31, `nvidia-smi` et `ollama ps`, prompts de RAG de 5 Passages, soit environ 1 700 jetons, avec un contexte de 8192) : `ministral-3:8b` occupe environ 6,9 Gio et `qwen3-embedding:0.6b` environ 1,3 Gio. Avec les deux modèles chargés, 10 692 MiB sont utilisés sur 12 282 MiB (le bureau Windows en prenait 2 256 MiB). C'est une observation sur cette machine, pas un résultat d'évaluation.

### Reranking

La recherche vectorielle récupère `RAG_RETRIEVAL_CANDIDATES` candidats (20 par défaut) ; un cross-encodeur (`BAAI/bge-reranker-v2-m3`, `RAG_RERANKER_MODEL`) les réordonne, et seuls les `RAG_RERANKING_KEEP` premiers (5 par défaut) sont fournis au générateur, dans cet ordre : la numérotation des Sources citées le suit. `RAG_RERANKING_ENABLED=false` désactive le reranking (les premiers candidats de la recherche sont gardés, dans l'ordre de la recherche), sans autre changement, pour mesurer avant et après.

Le reranker tourne dans le processus Python, sur le processeur par défaut (`RAG_RERANKER_DEVICE=cpu`, `cuda` possible avec un PyTorch qui l'inclut). Sous Windows, `uv sync` installe le PyTorch CPU de PyPI (environ 120 Mo à télécharger pour `torch`, sans paquet CUDA). Le modèle (environ 2,3 Go) est téléchargé depuis Hugging Face au premier usage ; `uv run hf download BAAI/bge-reranker-v2-m3` le récupère à l'avance, et `verifier` dit s'il est dans le cache. Il est chargé à la construction du pipeline : la commande `demander` le recharge à chaque appel, `servir` une seule fois.

**Vitesse observée** (processeur Intel Core i7-14700KF, 20 coeurs physiques, PyTorch CPU à 20 threads, le 2026-10-31) : environ 8 s pour réordonner 20 candidats d'environ 1 500 caractères, après un chargement d'environ 18 s. C'est une observation sur cette machine, pas un résultat d'évaluation.

Les réglages (modèles, tailles de passages, etc.) ont des valeurs par défaut et se remplacent par des variables d'environnement préfixées par `RAG_` (par exemple `RAG_EMBEDDING_MODEL`). Voir `src/rag_provence/config.py`.

## Licences et attribution

- Le code de ce dépôt est sous licence MIT (voir `LICENSE`).
- Les contenus interrogés proviennent de Wikipédia en français et sont disponibles sous licence [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/deed.fr). Chaque réponse citera l'article d'origine et sa révision, avec un lien. Le dépôt ne contient ni le texte des articles ni les index.
