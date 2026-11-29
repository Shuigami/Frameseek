# Frameseek

Moteur de recherche de scènes vidéo en langage naturel. On décrit un moment
(« un personnage court sous la pluie la nuit », « quelqu'un parle de trahison ») et
Frameseek renvoie le plan exact avec son timecode, sa miniature et une lecture directe.

Il cherche à la fois dans l'image (embeddings vision-langage SigLIP 2) et dans les
dialogues (transcription Whisper + BGE-M3), puis fusionne les deux (Reciprocal Rank Fusion).

> Statut : phase 3, démo locale complète (API + front). Démo en ligne prévue sur `frameseek.shuii.net`.

## Structure

| Dossier    | Contenu                                                     |
|------------|-------------------------------------------------------------|
| `indexer/` | Pipeline d'indexation hors ligne (plans, embeddings, Whisper) |
| `api/`     | FastAPI : `/api/search`, `/api/films`, miniatures et vidéos   |
| `web/`     | Front SvelteKit + Tailwind (recherche, grille, lecteur au timecode) |
| `eval/`    | Jeu de requêtes annotées et scripts de benchmark              |
| `deploy/`  | Compose et config de production (VPS)                         |

## Démarrer

```sh
uv sync                    # Python 3.12 + dépendances de dev
uv run pre-commit install
uv run pytest
docker compose up -d       # Qdrant sur http://localhost:6333
```

Les films vont dans `media/` (ignoré par git) et sont décrits dans [`corpus.toml`](corpus.toml).

## Indexer (PC avec GPU NVIDIA)

```sh
uv sync --group indexer    # torch CUDA, SigLIP 2, Whisper, BGE-M3
uv run frameseek index     # tout le corpus ; `frameseek index sintel` pour un seul film
uv run frameseek export    # snapshots Qdrant + miniatures + films.json dans data/export/
```

Chaque étape (plans, images clés, SigLIP 2, transcription, fenêtres de dialogue, BGE-M3)
est mise en cache dans `data/index/<hash du fichier>/` : une indexation interrompue reprend
là où elle s'était arrêtée, et relancer un film déjà indexé ne fait que le renvoyer à Qdrant.
La dernière étape produit une copie MP4 720p de chaque film, lisible dans tous les navigateurs.

## Lancer la démo

```sh
(cd web && npm install && npm run build)   # front statique dans web/build
uv run uvicorn main:app --app-dir api      # API + front sur http://localhost:8000
```

Pour travailler sur le front : `npm run dev` dans `web/` (il renvoie `/api`, `/thumbs` et
`/media` vers l'API sur le port 8000).

Une requête est encodée deux fois : SigLIP 2 cherche dans les images clés, BGE-M3 (dense +
sparse) dans les répliques. Chaque réplique est rattachée aux plans qu'elle chevauche, les deux
classements sont fusionnés par RRF au niveau du plan, puis les plans voisins d'un même film
sont regroupés en scènes.

## Médias

La démo n'utilise que des films sous licence libre.

| Film | Studio | Licence |
|------|--------|---------|
| Sintel (2010) | Blender Foundation | CC BY 3.0 |
| Tears of Steel (2012) | Blender Foundation | CC BY 3.0 |
| Big Buck Bunny (2008) | Blender Foundation | CC BY 3.0 |
| Elephants Dream (2006) | Blender Foundation | CC BY 2.5 |
| Cosmos Laundromat: First Cycle (2015) | Blender Institute | CC BY-SA 3.0 |
| Caminandes 3: Llamigos (2016) | Blender Institute | CC BY 3.0 |
| Spring (2019) | Blender Studio | CC BY 4.0 |
| Sprite Fright (2021) | Blender Studio | CC BY 4.0 |
| Charge (2022) | Blender Studio | CC BY 4.0 |
| Wing It! (2023) | Blender Studio | CC BY 4.0 |

© Blender Foundation. La source et la licence de chaque fichier sont dans
[`corpus.toml`](corpus.toml) ; les licences des films récents sont celles de leur fiche
Wikimedia Commons.
