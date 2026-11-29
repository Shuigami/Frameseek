# Frameseek

Moteur de recherche de scènes vidéo en langage naturel. On décrit un moment
(« un personnage court sous la pluie la nuit », « quelqu'un parle de trahison ») et
Frameseek renvoie le plan exact avec son timecode, sa miniature et une lecture directe.

Il cherche à la fois dans l'image (embeddings vision-langage SigLIP 2) et dans les
dialogues (transcription Whisper + BGE-M3), puis fusionne les deux (Reciprocal Rank Fusion).

> Statut : phase 0 (socle). Démo prévue sur `frameseek.shuii.net`.

## Structure

| Dossier    | Contenu                                                     |
|------------|-------------------------------------------------------------|
| `indexer/` | Pipeline d'indexation hors ligne (plans, embeddings, Whisper) |
| `api/`     | FastAPI : `/search`, `/scene/{id}`, `/films`, `/metrics`      |
| `web/`     | Front (barre de recherche, grille, lecteur au timecode)       |
| `eval/`    | Jeu de requêtes annotées et scripts de benchmark              |
| `deploy/`  | Compose et config de production (VPS)                         |

## Démarrer

```sh
uv sync                    # Python 3.12 + dépendances de dev
uv run pre-commit install
uv run pytest
docker compose up -d       # Qdrant sur http://localhost:6333
```

Les films vont dans `media/` (ignoré par git).

## Médias

La démo n'utilise que des films sous licence libre.

| Film | Studio | Licence |
|------|--------|---------|
| Sintel (2010) | Blender Foundation | CC BY 3.0 |
| Tears of Steel (2012) | Blender Foundation | CC BY 3.0 |
| Big Buck Bunny (2008) | Blender Foundation | CC BY 3.0 |

© Blender Foundation, durian.blender.org / mango.blender.org / peach.blender.org.
