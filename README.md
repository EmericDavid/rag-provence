# Assistant RAG Provence

Assistant RAG en français qui répond à des questions sur un sous-ensemble de Wikipédia FR, en citant ses sources. Tout tourne en local : le modèle de langage, les embeddings, le reranker et la base vectorielle. Projet de démonstration pour un portfolio.

Chaque réponse est suivie de ses Sources citées (article, section, Révision, lien). Quand les Passages fournis ne suffisent pas, l'assistant répond qu'il ne trouve pas la réponse dans les sources.

La méthode d'évaluation et les résultats mesurés sont détaillés plus bas.

## Périmètre du Corpus

Le Corpus regroupe les articles de Wikipédia FR rattachés, par les catégories, à la région administrative Provence-Alpes-Côte d'Azur. Ce n'est pas la Provence historique : Nice et les Alpes-Maritimes en font partie. Le Manifeste versionné (`corpus/manifeste.json`) fige la liste : titre, identifiant de page et identifiant de Révision de chaque article. Il compte 4 037 articles (parcours des catégories à la profondeur 2, sans les articles de type Liste, avec un plafond de 5 000 qui n'a pas été atteint). 4 036 textes ont été téléchargés et indexés, car la Révision de « Terre cuite provençale » avait changé entre la construction du Manifeste et le téléchargement. L'index contient 33 892 Passages.

Les textes de ces 4 036 articles sont fournis dans `data/` : l'installation n'a rien à télécharger depuis Wikipédia. Les index ne sont pas versionnés.

## Architecture

```mermaid
flowchart LR
    W[Wikipédia FR<br/>API MediaWiki] --> M[Corpus et Manifeste<br/>titres, pages, Révisions]
    M --> D[Découpage par sections<br/>en Passages]
    D --> I[Indexation<br/>embeddings qwen3-embedding:0.6b<br/>puis Qdrant]
    Q[Question] --> R[Recherche vectorielle<br/>20 candidats]
    I --> R
    R --> K[Reranking<br/>bge-reranker-v2-m3<br/>5 Passages gardés]
    K --> G[Génération<br/>ministral-3:8b]
    G --> S[Réponse et Sources citées]
```

- Constitution du Corpus : `corpus construire` parcourt les catégories et écrit le Manifeste ; `corpus telecharger` récupère le texte brut des Révisions listées.
- Découpage : par sections, en Passages de 1 500 caractères au plus avec 200 de chevauchement.
- Indexation : embeddings par Ollama, stockage dans Qdrant en serveur Docker.
- Recherche : recherche vectorielle exacte des 20 meilleurs candidats.
- Reranking : un cross-encodeur dans le processus Python réordonne les candidats, les 5 premiers sont gardés.
- Génération : `ministral-3:8b` via Ollama, qui cite ses Passages.
- Interface : API FastAPI et page HTML.

## Méthode d'évaluation

- Jeu d'évaluation : 60 questions validées par l'auteur (`eval/questions-candidates.json`), dont 55 avec un Article de référence et 5 sans réponse dans le Corpus.
- Vérité terrain au niveau de l'article : une recherche réussit si un Passage de l'Article de référence figure parmi les k premiers résultats classés.
- hit@k : part des questions dont l'Article de référence apparaît dans les k premiers résultats, calculée sur les 20 candidats classés. MRR : moyenne de l'inverse du rang du premier Passage de l'Article de référence.
- Ces métriques ne portent que sur les 55 questions avec Article de référence. Les 5 Questions sans réponse sont exécutées à part et leur résultat est consigné pour la relecture.
- Réglages figés : recherche exacte, température 0, graine 42, 20 candidats, 5 Passages gardés, reranker sur processeur.
- Le rang compte les Passages sans les dédoublonner par article.
- Provenance des questions : proposées par un modèle de langage à partir d'articles tirés au sort (graine 20261031), puis validées une à une par l'auteur.

## Résultats mesurés

Mesure du 2026-10-31 sur le Corpus complet (4 036 articles, 33 892 Passages), 55 questions avec Article de référence, en recherche approximative (le réglage d'alors ; voir sous le tableau pour la recherche exacte). Source : `eval/results/resultats-2026-10-31.json` (commande `evaluer`).

| métrique | sans reranking | avec reranking |
|---|---|---|
| hit@1 | 0,636 | 0,873 |
| hit@3 | 0,782 | 0,964 |
| hit@5 | 0,855 | 0,964 |
| hit@10 | 0,927 | 0,964 |
| hit@20 | 0,964 | 0,964 |
| MRR | 0,732 | 0,915 |

Précision de l'écart : une question vaut environ 1,8 point sur 55 questions, sur une seule machine. Quatre exécutions ont donné exactement les mêmes métriques, les mêmes rangs et les mêmes réponses aux Questions sans réponse : deux le 2026-10-31, une le 2026-11-30 après réindexation complète (`eval/results/resultats-2026-11-30.json`) et une le même jour sur un clone neuf, en recherche exacte (`eval/results/resultats-2026-11-30-clone-recherche-exacte.json`). Sur ce clone, la recherche approximative alors employée avait d'abord manqué l'Article de référence d'une question (Q12) : chaque métrique perdait une question (`eval/results/resultats-2026-11-30-clone-recherche-approximative.json`). La recherche est exacte depuis ; sur l'index d'origine, elle rend les mêmes 20 candidats que l'approximative pour les 55 questions. Cette répétition ne dit rien des autres questions : les intervalles sont larges ; les écarts de hit@1 et de MRR avant et après reranking sont nettement plus grands qu'une ou deux questions, mais le tableau ne permet pas d'aller plus loin. Avec reranking, les Articles de référence de Q18 et Q32 ne sont pas retrouvés dans les 20 candidats (hit@20 identique avec et sans reranking : le reranking ne fait que réordonner ces 20 candidats). hit@k est calculé sur les 20 candidats rerankés, pas sur les 5 Passages réellement fournis au générateur.

Les modèles sont identifiés dans le fichier de résultats par leur empreinte Ollama et par la révision du reranker.

**Variantes non mesurées.** Les variantes envisagées (embeddings `qwen3-embedding:4b`, reranker Qwen3) n'ont pas été mesurées : leur mesure a été abandonnée. Aucun résultat n'est donc donné pour elles.

## Relecture manuelle de fidélité

La relecture porte sur 20 questions avec réponse tirées à graine fixe (42) et sur les 5 Questions sans réponse, avec les réponses générées le 2026-10-31 (température 0, graine 42). Pour chaque réponse, l'auteur a saisi trois verdicts, oui ou non. Aucun modèle ne juge. Le fichier rempli est `eval/relecture-fidelite.md`.

Nombre de « oui » :

| verdict | 20 questions avec réponse | 5 Questions sans réponse |
|---|---|---|
| fidèle aux sources citées | 18 sur 20 | 5 sur 5 |
| sources citées correctes | 19 sur 20 | 5 sur 5 |
| répond à la question | 13 sur 20 | 0 sur 5 |

Lecture du tableau :

- Les 5 Questions sans réponse ont reçu le refus attendu : « 0 sur 5 » à « répond à la question » est donc le comportement voulu.
- Sur les 20 questions avec réponse, 4 ont reçu un refus (Q18, Q35, Q38, Q49). Ces refus, sans Source citée, ont été jugés « oui » sur les deux premiers verdicts : ils comptent dans les « 18 sur 20 » et « 19 sur 20 ».
- Les 7 réponses jugées « non » à « répond à la question » sont décrites dans les limites ci-dessous.

Les comptes sont obtenus avec :

```powershell
uv run python -m rag_provence compter-relecture eval/relecture-fidelite.md
```

## Reproduire

Les étapes se suivent dans l'ordre, à partir du clonage. Les commandes sont écrites en PowerShell et se lancent à la racine du dépôt. Seul Windows a été essayé.

L'installation a été essayée le 2026-11-30 sur un clone neuf, sur la machine de l'auteur : dossier vide, environnement Python et index recréés. Les programmes, Python, les modèles Ollama, le reranker et l'image Docker de Qdrant déjà présents ont été réutilisés. Elle n'a pas été essayée sur une machine vierge.

### Prérequis

À installer avant de commencer, avec les versions essayées et la place occupée par le programme sur la machine d'essai :

| programme | version essayée | place occupée |
|---|---|---|
| [Git](https://git-scm.com/) | 2.47.1 | 0,43 Go |
| [uv](https://docs.astral.sh/uv/) | 0.11.23 | 0,07 Go |
| [Ollama](https://ollama.com/) | 0.40.13 | 3,32 Go |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | 4.41.2 (moteur 28.1.1, Compose 2.35.1) | 3,30 Go, disque virtuel non compté |

Python 3.12, demandé par le fichier `.python-version` : uv emploie un Python 3.12 déjà installé (essayé avec la 3.12.10) ou en télécharge un (cas non essayé). Les étapes ont été essayées avec PowerShell 7.7.0, et `start.ps1` aussi avec Windows PowerShell 5.1.

Matériel utilisé : processeur Intel Core i7-14700KF, 31,8 Gio de RAM, GPU NVIDIA RTX 4070 SUPER avec 12 Go de mémoire vidéo (pilote 621.14), Windows 11 (build 26200). Aucun autre matériel n'a été essayé : la configuration minimale n'est pas connue.

Place occupée par le projet, relevée après l'essai du 2026-11-30 :

| élément | place |
|---|---|
| dépôt cloné, textes compris | 34 Mo |
| environnement Python (`.venv` et cache uv, qui partagent leurs fichiers) | 0,86 Go |
| modèles Ollama | 6,66 Go |
| reranker (cache Hugging Face) | 2,29 Go |
| image Docker de Qdrant | 276 Mo |
| volume de Qdrant après ingestion | 548 Mo |
| total de ces lignes | environ 10,7 Go, sans les programmes (environ 7,1 Go au tableau précédent) ni le disque virtuel de Docker |

### 1. Cloner le dépôt

```powershell
git clone https://github.com/EmericDavid/rag-provence.git
cd rag-provence
```

### 2. Créer l'environnement Python

```powershell
uv sync
```

### 3. Télécharger les modèles

Ollama doit être démarré.

```powershell
ollama pull ministral-3:8b
ollama pull qwen3-embedding:0.6b
uv run hf download BAAI/bge-reranker-v2-m3
```

### 4. Démarrer Qdrant

Docker Desktop doit être démarré, et le port 6333 libre : un autre Qdrant, dont celui d'un second clone de ce dépôt, s'arrête avec `docker compose stop` dans son dossier.

```powershell
docker compose up -d
uv run python -m rag_provence verifier
```

À ce stade, `verifier` signale une seule chose manquante : la collection, créée par l'ingestion.

### 5. Indexer le Corpus

Les textes sont déjà dans `data/` : aucun téléchargement depuis Wikipédia n'est nécessaire.

```powershell
uv run python -m rag_provence indexer --manifeste corpus/manifeste.json
```

Un avertissement signale l'article du Manifeste sans texte fourni (« Terre cuite provençale ») : c'est attendu.

Une fois téléchargé (étape 3), le reranker se charge sans contacter Hugging Face. S'il manque un fichier (configuration, poids ou tokenizer), `verifier` le signale et le chargement le demande à Hugging Face ; si le tokenizer reste introuvable, le chargement s'arrête avec la commande à lancer.

`indexer` lit le Manifeste et les textes (`data/`), découpe chaque article par sections, embedde les Passages par lots (`RAG_EMBEDDING_BATCH_SIZE`, 32 par défaut) et les écrit dans Qdrant. Sur le Corpus complet : 4 036 articles, 33 892 Passages, **7 min 01 s** sur un clone neuf (2026-11-30) et 7 min 11 s lors d'une réindexation le même jour, soit 12 à 13 ms par Passage.

Une exécution du 2026-10-31 avait demandé 126 min 25 s. La cause : les adresses par défaut des services employaient `localhost`, que Windows résout d'abord en `::1`, alors que Qdrant et Ollama n'écoutent ici que sur `127.0.0.1`. Chaque nouvelle connexion attendait environ 2 s le refus sur `::1`. Le client Python de Qdrant ne réutilise pas les connexions vers un hôte local, donc chacune de ses requêtes payait ce délai, trois fois par lot ; pendant cette attente, la connexion à Ollama expirait (5 s d'inactivité) et se rouvrait avec le même délai. Le journal d'Ollama montre 838 pauses d'au moins 4 s (médiane 8,3 s) pour 838 lots, et des requêtes d'embeddings occupant 9 % de la durée ; le 2026-11-30, aucune pause de ce type et 89 %. La recherche des 20 candidats (trois requêtes à Qdrant, vecteur fixe sans calcul d'embedding) est passée de 6,18 s à 0,022 s (médianes de 10 exécutions). Les réglages par défaut emploient désormais `127.0.0.1`.

Sans ce délai, un autre problème est apparu : une première réindexation du 2026-11-30 s'est arrêtée après 205 articles. Windows a refusé à Ollama une connexion vers son propre processus d'inférence, le port choisi venant d'être utilisé (événement TCP/IP 4227 à l'instant de l'erreur). Ollama désactive la réutilisation des connexions vers ce processus : d'après le code de la version 0.40.13, chaque Passage en ouvre trois (découpage en jetons, état du processus, calcul), et chaque connexion fermée reste retenue 120 s sur cette machine. Le défaut est signalé ([ollama/ollama, signalement 18392](https://github.com/ollama/ollama/issues/18392)) et, au 2026-11-30, la version 0.40.19 conservait ce réglage. Quand Ollama signale cet échec, l'ingestion redemande désormais le lot, avec des attentes croissantes (127 s au total) signalées à l'écran. Les deux exécutions mesurées ci-dessus n'ont rencontré aucune erreur : cette reprise n'est vérifiée que par les tests, avec un Ollama simulé.

La commande est relançable : un article déjà indexé avec la même Révision, le même découpage (`RAG_PASSAGE_MAX_CHARS`, `RAG_PASSAGE_OVERLAP_CHARS`) et le même modèle d'embeddings n'est ni recalculé ni réécrit, et la commande dit « L'index n'a pas changé ». Une ingestion interrompue reprend où elle s'est arrêtée. Changer le modèle d'embeddings (`RAG_EMBEDDING_MODEL`) impose de réindexer avec `--reindexer` : le modèle et la dimension des vecteurs sont enregistrés dans la collection, et `indexer` refuse de les mélanger. Les index (volume Docker de Qdrant) ne sont pas versionnés.

### 6. Poser une question

```powershell
uv run python -m rag_provence demander "Pourquoi les papes se sont-ils installés à Avignon ?"
```

### 7. Ouvrir la page web

```powershell
uv run python -m rag_provence servir
```

`servir` lance l'API et la page web (http://127.0.0.1:8000/). La page affiche la réponse au fil de l'eau (route `POST /ask/stream`, événements `fragment`, puis `final` avec les Sources citées et l'indicateur de refus, ou `error`). La route `POST /ask` renvoie la même réponse en une fois, et `/health` l'état des dépendances.

Latence d'une question de bout en bout, mesurée le 2026-11-30 sur la machine décrite plus haut (médiane, puis minimum et maximum) :

| méthode | avec reranking | sans reranking |
|---|---|---|
| `servir`, jusqu'au premier fragment | 8,2 s (6,9 à 9,7) | 0,4 s (0,3 à 0,5) |
| `servir`, jusqu'à la réponse complète | 8,7 s (7,5 à 10,2) | 0,9 s (0,5 à 1,4) |
| `demander`, un processus neuf par question | 16,0 s (15,8 à 16,2) | 1,8 s (1,8 à 1,9) |

Méthode : une seule série, modèles Ollama déjà chargés, durées vues du client. Pour `servir` (route `POST /ask/stream`), les 10 premières questions du Jeu d'évaluation ayant un Article de référence (Q01 à Q10), l'une après l'autre, après une question d'échauffement non comptée ; les refus sont comptés (2 sur 10 avec reranking, 3 sur 10 sans). Pour `demander`, la question Q03 du Jeu d'évaluation 5 fois après une exécution non comptée, du lancement à la sortie, chargement du reranker compris. Avec les anciennes adresses en `localhost`, les mêmes méthodes donnaient, avec reranking, 18,7 s avec `servir` et 26,4 s avec `demander`. Pendant l'évaluation, la recherche et le reranking prennent environ 7,2 s par question (398,4 s pour 55 questions). Ces durées précèdent le passage à la recherche exacte : sur l'index du clone, une requête à Qdrant prend en médiane 4,9 ms en recherche exacte et 4,0 ms en recherche approximative (10 exécutions, vecteur fixe).

### Relancer la démonstration

Une fois l'installation faite, `start.ps1` démarre la démonstration en une commande :

```powershell
.\start.ps1
```

Le script synchronise l'environnement Python, démarre Ollama, Docker Desktop et Qdrant s'ils ne tournent pas, lance la vérification, puis le serveur, et ouvre la page dans le navigateur. Ctrl+C arrête le serveur ; Ollama et Qdrant restent démarrés. Il n'indexe pas le Corpus (étape 5). Options : `-Installer` (télécharge d'abord les modèles et le reranker), `-Port 8080`, `-SansNavigateur`.

Si PowerShell refuse d'exécuter le script (stratégie d'exécution `Restricted`, celle d'un Windows client non configuré), cette commande l'autorise pour ce seul lancement, sans modifier de réglage :

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

### Durées relevées

Essai du 2026-11-30, une exécution par ligne sauf mention. Sauf pour `uv sync` avec un cache vide, mesuré avant, les étapes 1 à 7 et `start.ps1` ont été mesurées pendant que le téléchargement facultatif des textes tournait sur la machine (une requête à la fois).

| étape | durée | conditions |
|---|---|---|
| 1. cloner | 1 s | depuis un dossier local ; depuis un dépôt distant : non mesurée |
| 2. `uv sync` | 18 s | cache uv vide, paquets téléchargés ; 5 s avec les paquets en cache |
| 3. modèles Ollama | non mesurée | modèles déjà téléchargés, réutilisés (`ollama pull` : environ 1 s chacun) |
| 3. reranker (2,29 Go) | 57 s | mesure du 2026-10-31 ; réutilisé pendant l'essai |
| 4. `docker compose up -d` | moins de 1 s | image déjà présente ; son téléchargement : non mesurée |
| 4. `verifier` | 5 s | première exécution |
| 5. `indexer` | 8 min 06 s | commande complète, dont 7 min 01 s d'ingestion affichée |
| 6. `demander` | 29 s puis 25 s | deux exécutions de la question de l'étape 6 |
| 7. `servir` | 15 s | jusqu'à la page disponible |
| `start.ps1` | 28 s | Ollama et Qdrant arrêtés, Docker Desktop démarré ; jusqu'à la page disponible |
| `evaluer` | 7 min 45 s | commande complète, sur l'index du clone |
| téléchargement facultatif des textes | 40 min 54 s | 4 037 articles demandés : 3 076 textes écrits, 961 ignorés (Révision changée) |

Non essayé : le démarrage de Docker Desktop par `start.ps1`, l'ouverture automatique du navigateur et l'arrêt par Ctrl+C.

### Obtenir d'autres textes (facultatif)

Pour un autre périmètre, `corpus construire` écrit un nouveau Manifeste depuis une catégorie, `corpus telecharger` récupère les textes, puis `indexer` les indexe. Wikimedia exige un contact dans le User-Agent : une adresse e-mail ou une URL, fournie par la personne qui installe, passée par l'environnement et jamais écrite dans un fichier du dépôt. Remplacer `votre-contact` et la catégorie :

```powershell
$env:RAG_WIKIMEDIA_CONTACT = "votre-contact"
uv run python -m rag_provence.corpus construire --racine "Catégorie:Fontaine-de-Vaucluse" --manifeste data-autre/manifeste.json
uv run python -m rag_provence.corpus telecharger --manifeste data-autre/manifeste.json --donnees data-autre
uv run python -m rag_provence indexer --manifeste data-autre/manifeste.json --donnees data-autre --reindexer
```

`telecharger` n'affiche rien avant la fin. `--reindexer` remplace l'index ; sans cette option, les nouveaux articles s'ajoutent à ceux déjà indexés. Le dossier `data-autre/` laisse intacts les textes et le Manifeste fournis. `construire` s'arrête par défaut à la profondeur 2 et à 3 000 articles (`--profondeur`, `--plafond`).

### Reproduire l'évaluation

```powershell
uv run python -m rag_provence evaluer
uv run python -m rag_provence preparer-relecture --sortie eval/relecture-nouvelle.md
```

`evaluer` écrit un fichier de résultats dans `eval/results/` (durée du 2026-11-30 : 437,8 s au total, contre 1 031,6 s le 2026-10-31, avant la correction des adresses). `preparer-relecture` génère le fichier de la relecture de fidélité. Elle refuse d'écraser un fichier qui contient déjà des verdicts, ce qui est le cas de `eval/relecture-fidelite.md` : indiquer un autre chemin avec `--sortie`.

### Tests

```powershell
uv run pytest
uv run mypy
```

Les tests s'exécutent sans Docker, sans Ollama, sans GPU et sans réseau.

### Réglages

Les réglages (modèles, tailles de Passages, nombre de candidats, etc.) ont des valeurs par défaut et se remplacent par des variables d'environnement préfixées par `RAG_` (par exemple `RAG_EMBEDDING_MODEL`). Voir `src/rag_provence/config.py`. Ollama et Qdrant sont joints sur `127.0.0.1` ; pour d'autres adresses (`RAG_OLLAMA_URL`, `RAG_QDRANT_URL`), préférer une adresse IP à `localhost` sous Windows. `RAG_RERANKING_ENABLED=false` désactive le reranking, pour mesurer avant et après. `RAG_RETRIEVAL_CANDIDATES` (20) et `RAG_RERANKING_KEEP` (5) règlent le nombre de candidats et de Passages gardés.

Le reranker tourne dans le processus Python, sur le processeur par défaut (`RAG_RERANKER_DEVICE=cpu`). Sous Windows, `uv sync` installe le PyTorch CPU de PyPI ; la mesure sur GPU n'a pas été faite.

**Mémoire vidéo observée** (RTX 4070 SUPER, 12 Go, le 2026-10-31, `nvidia-smi` et `ollama ps`, prompts de 5 Passages, soit environ 1 700 jetons, contexte de 8192) : `ministral-3:8b` occupe environ 6,9 Gio et `qwen3-embedding:0.6b` environ 1,3 Gio. Avec les deux modèles chargés, 10 692 MiB sont utilisés sur 12 282 MiB (le bureau Windows en prenait 2 256 MiB). C'est une observation sur cette machine, pas un résultat d'évaluation.

## Limites connues

- **Échecs relevés à la relecture manuelle.** Dans les 7 cas ci-dessous, au moins une des phrases justificatives notées dans le Jeu d'évaluation ne figurait pas dans les 5 Passages fournis au modèle :
  - Q18 (oiseaux recensés en 2008) : refus, l'Article de référence n'étant pas parmi les 20 candidats.
  - Q35 (siège d'une intercommunalité) : refus, l'Article de référence étant fourni mais pas le Passage qui donne le siège.
  - Q38 (nom provençal d'un cercle villageois et occupations du soir) : refus complet, alors que les Passages fournis donnaient les occupations mais pas le nom.
  - Q41 (cimetière d'Avignon) : réponse partielle, la surface est donnée mais pas l'inhumation demandée, la ligne qui la mentionne n'étant pas dans les Passages fournis ; jugée non fidèle, car la réponse nomme un écrivain qu'aucun de ces Passages ne cite.
  - Q44 (carrières proches des Baux-de-Provence) : réponse partielle, le cinéaste est donné mais pas la société gestionnaire.
  - Q49 (antériorité de deux communautés de communes) : refus, les Passages fournis donnant la date de création d'une seule des deux.
  - Q53 (comparaison de deux canaux) : jugée non fidèle, et seul cas aux sources jugées incorrectes ; le modèle compare avec un autre canal que celui visé, affirme un résultat puis son contraire et ajoute une phrase de refus.
- **Article retrouvé, passage manquant.** Pour Q35, Q38, Q41, Q44, Q49 et Q53, un Article de référence figurait parmi les 5 Passages fournis sans que toute l'information demandée y soit : hit@k, mesuré au niveau de l'article, ne dit pas que la réponse est à la portée du modèle.
- **Relecture par une seule personne.** Les verdicts viennent de l'auteur seul, sur un échantillon de 20 réponses : ils ne permettent pas de généraliser.
- **Dérive des Révisions.** L'API d'extraits ne sert que la dernière Révision d'un article. Le 2026-11-30, 30 jours après le premier téléchargement, 961 des 4 037 articles du Manifeste avaient changé de Révision et le téléchargement les ignorait. C'est pourquoi les textes mesurés sont fournis avec le dépôt ; ils ne sont pas mis à jour.
- **Recherche exacte.** Chaque question est comparée à tous les Passages : ce choix serait à revoir pour un Corpus bien plus grand.
- **Latence du reranker.** Sur processeur, réordonner 20 candidats ajoute environ 8 s par question (médiane de 8,7 s avec reranking contre 0,9 s sans), ce qui est lent pour une interface. Les leviers (moins de candidats, GPU, troncature des Passages) n'ont pas été mesurés.
- **Refus non calibré.** Aucun seuil de pertinence n'est appliqué (`min_relevance_score` vaut `None`) : le refus dépend du seul comportement du modèle. Sur les 5 Questions sans réponse de la mesure de base, les 5 ont reçu le refus attendu, et la relecture a relevé 4 refus parmi les 20 questions avec réponse : ces échantillons sont trop petits pour en tirer une règle.
- **Questions Q15 et Q48.** Pour ces deux questions, la réponse attendue du jeu suit le texte de l'article de Wikipédia alors que l'auteur a des doutes sur l'exactitude de ce texte (une date pour Q15, l'identité d'un artiste pour Q48). Le jeu mesure la fidélité au Corpus, pas la vérité historique.
- **Périmètre par catégories.** Le Corpus dépend de la hiérarchie des catégories de Wikipédia : des articles pertinents peuvent manquer et des articles hors sujet peuvent s'y glisser. Le périmètre est celui de la région administrative, pas de la Provence historique.
- **Connexions refusées à l'ingestion.** Sous Windows, une ingestion complète peut échouer par intermittence, un port TCP étant réutilisé trop tôt (voir l'étape 5). La reprise automatique n'a pas été déclenchée en conditions réelles et ne couvre ni les écritures dans Qdrant ni la connexion à Ollama ; si l'ingestion s'arrête, relancer `indexer` reprend là où elle en était (sans `--reindexer`, qui recommencerait tout).
- **Mesure limitée.** 55 questions, une seule machine ; les variantes d'embeddings et de reranker n'ont pas été mesurées ; hit@k est mesuré au niveau de l'article et non de la justesse de la réponse générée, qui relève de la relecture de fidélité.

## Licences et attribution

- Le code de ce dépôt est sous licence MIT (voir `LICENSE`).
- Les contenus interrogés proviennent de Wikipédia en français et sont disponibles sous licence [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/deed.fr). Chaque réponse cite l'article d'origine et sa Révision, avec un lien. Le dépôt contient le texte brut des articles du Corpus (`data/`), sous CC BY-SA, avec son attribution (`data/README.md`) ; il ne contient pas les index. Les Passages reproduits dans `eval/relecture-fidelite.md` sont des extraits de Wikipédia et restent eux aussi sous CC BY-SA.
