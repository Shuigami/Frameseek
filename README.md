# Frameseek

Moteur de recherche de scènes vidéo en langage naturel. On décrit un moment
(« un personnage court sous la pluie la nuit », « quelqu'un parle de trahison ») et
Frameseek renvoie le plan exact avec son timecode, sa miniature et une lecture directe.

Il cherche à la fois dans l'image (embeddings vision-langage SigLIP 2) et dans les
dialogues (transcription Whisper + BGE-M3), puis fusionne les deux (Reciprocal Rank Fusion).

**Démo en ligne : https://frameseek.shuii.net**

![Recherche « un dragon dans la neige », lecture au bon timecode, puis une recherche dans les dialogues](docs/demo.gif)

| Sur 106 requêtes annotées | Recall@1 | Recall@5 | MRR | Latence p50 |
|---|---|---|---|---|
| Image seule (SigLIP 2) | 39 % | 58 % | 0,468 | |
| Dialogue seul (BGE-M3 dense + sparse) | 42 % | 44 % | 0,429 | |
| **Hybride (servi par le site)** | **68 %** | **92 %** | **0,787** | **296 ms** sur un VPS sans GPU |

Détail, variantes et limites dans [Évaluation](#évaluation) et sur la
[page Benchmarks](https://frameseek.shuii.net/benchmarks/).

## Architecture

```mermaid
flowchart LR
    subgraph PC["PC de dev, GPU (hors ligne)"]
        F[Film] --> S[PySceneDetect<br>plans + images clés]
        F --> W[faster-whisper<br>répliques horodatées]
        S --> SI[SigLIP 2<br>vecteurs image]
        W --> B[BGE-M3<br>dense + sparse]
    end
    subgraph VPS["VPS, 2 vCPU sans GPU"]
        Q[Qdrant<br>shots + dialogue]
        A[FastAPI<br>encodeurs ONNX int8]
        UI[SvelteKit]
    end
    SI -- frameseek publish --> Q
    B -- frameseek publish --> Q
    UI -- requête --> A
    A -- 2 recherches --> Q
    A -- fusion RRF en scènes --> UI
```

Le travail lourd (vision, transcription) se fait une fois par film sur le PC de dev. Le serveur
n'encode que la requête, deux fois : SigLIP 2 pour chercher dans les images clés, BGE-M3 dans les
répliques. Les deux classements sont fusionnés au niveau du plan, puis les plans voisins sont
regroupés en scènes.

## Choix techniques

- **SigLIP 2 plutôt que CLIP** : mesuré, pas supposé. 58 % contre 34 % au top 5, et 59 % contre
  19 % sur les requêtes en français, que CLIP n'a jamais vues.
- **BGE-M3 dense + sparse** pour les dialogues : un seul modèle multilingue qui donne à la fois
  le sens (dense) et les mots exacts (sparse). Le sparse fait passer les requêtes mixtes de 32 %
  à 59 % : noms propres et mots rares comptent.
- **Reciprocal Rank Fusion** plutôt qu'une somme de scores : les scores d'image et de dialogue
  n'ont pas la même échelle, les rangs si. Un seuil sur les dialogues est indispensable, sinon des
  répliques hors sujet passent devant le bon plan (recall@1 de 68 % à 26 %).
- **Indexer hors ligne, servir sur CPU** : Whisper et SigLIP sur les images demandent un GPU, mais
  une seule fois par film. En production, les deux encodeurs de requête tournent en ONNX int8,
  poids mappés depuis le disque : ~450 Mo de RAM pour la même qualité, sur un VPS de 4 Go partagé
  avec d'autres projets.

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

## Mettre en ligne

Le VPS n'a pas de GPU : l'indexation se fait sur le PC de dev, le serveur ne fait qu'encoder la
requête et interroger Qdrant. Les deux encodeurs de requête tournent sur CPU en ONNX int8
(`frameseek export-onnx`, environ 1,1 Go de poids mappés depuis le disque, ~450 Mo de RAM propre) ;
l'export vérifie qu'ils restent fidèles à torch (cosinus ≥ 0,98) et le hybride garde 92 % au top 5.

```sh
uv run frameseek export-onnx                    # encodeurs CPU dans data/models/
git tag v0.1.0 && git push --tags               # CI : image ghcr.io/shuigami/frameseek
uv run frameseek publish --host user@serveur    # index, vidéos, modèles, puis redémarrage
```

`publish` n'envoie que les fichiers nouveaux ou modifiés (ssh + tar), y compris les vecteurs de
chaque film (5 Mo en tout), reconstruit les collections Qdrant sur le serveur et redémarre l'app. Sur le serveur, la démo tourne dans `/srv/frameseek` (à créer une
fois, au nom de l'utilisateur ssh)
([`deploy/compose.yml`](deploy/compose.yml)) derrière un Caddy partagé ; l'API limite à
30 recherches par minute et par IP et garde en cache les 512 dernières requêtes.

## Évaluation

```sh
uv run frameseek eval                    # toutes les variantes
uv run frameseek eval --config hybrid    # une seule
```

106 requêtes annotées ([`eval/queries.jsonl`](eval/queries.jsonl)) : 47 visuelles, 37 de dialogue,
22 mixtes, dont 32 en français. Une requête est réussie au rang *k* si une des *k* premières
scènes est dans le bon film et chevauche le moment attendu. Résultats détaillés dans
[`eval/results/`](eval/results/), et sur la page Benchmarks du site.

| Variante | Recall@1 | Recall@5 | Recall@10 | MRR | Latence p50 |
|---|---|---|---|---|---|
| Image seule (SigLIP 2) | 39 % | 58 % | 64 % | 0,468 | 24 ms |
| Image seule (CLIP ViT-B/32) | 19 % | 34 % | 43 % | 0,264 | — |
| Image seule, 1 image clé par plan | 39 % | 57 % | 62 % | 0,467 | 23 ms |
| Dialogue seul (dense) | 35 % | 37 % | 37 % | 0,357 | 30 ms |
| Dialogue seul (dense + sparse) | 42 % | 44 % | 44 % | 0,429 | 30 ms |
| **Hybride RRF (par défaut)** | **68 %** | **92 %** | **94 %** | **0,787** | **44 ms** |
| Hybride sans seuil sur les dialogues | 26 % | 88 % | 97 % | 0,487 | 46 ms |

Latence mesurée sur une RTX 4060 (encodage de la requête compris). En production, sur un VPS
à 2 vCPU sans GPU avec les encodeurs ONNX int8, l'hybride garde la même qualité (recall@5 92 %,
MRR 0,80) et répond en **296 ms** en médiane (p95 347 ms).

Ce que ça montre :
- **La fusion est l'essentiel du gain** : l'image trouve les requêtes visuelles (98 % au top 5),
  les dialogues trouvent les répliques (89 %), l'hybride couvre les deux (92 % au total).
- **SigLIP 2 plutôt que CLIP** : 58 % contre 34 % au top 5, et 59 % contre 19 % en français,
  CLIP n'ayant appris que l'anglais.
- **Le sparse de BGE-M3 aide les requêtes mixtes** (32 % → 59 %) : les mots exacts et les noms
  propres comptent.
- **Le seuil sur les dialogues est indispensable** : sans lui, des répliques hors sujet passent
  devant le bon plan et le recall@1 tombe de 68 % à 26 %.
- **Trois images clés par plan n'apportent presque rien** sur un corpus fait surtout de plans
  courts (58 % contre 57 %).

Limites : les requêtes ont été écrites à partir de planches-contact et des transcriptions, ce
qui favorise un peu l'image ; les seuils ont été choisis sur ce même jeu ; 106 requêtes, c'est
un écart de ±5 points environ sur un recall.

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
