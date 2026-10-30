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

Les réglages (modèles, tailles de passages, etc.) ont des valeurs par défaut et se remplacent par des variables d'environnement préfixées par `RAG_` (par exemple `RAG_EMBEDDING_MODEL`). Voir `src/rag_provence/config.py`.

## Licences et attribution

- Le code de ce dépôt est sous licence MIT (voir `LICENSE`).
- Les contenus interrogés proviennent de Wikipédia en français et sont disponibles sous licence [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/deed.fr). Chaque réponse citera l'article d'origine et sa révision, avec un lien. Le dépôt ne contient ni le texte des articles ni les index.
