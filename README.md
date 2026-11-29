# Frameseek

Natural-language search engine for video scenes. Describe a moment ("a character running in
the rain at night", "someone talks about betrayal") and Frameseek returns the exact shot, with
its timecode and thumbnail, and plays it from that point.

It searches both the picture (SigLIP 2 vision-language embeddings) and the dialogue (Whisper
transcription + BGE-M3), then merges the two with Reciprocal Rank Fusion. Queries work in English
and French.

**Live demo: https://frameseek.shuii.net** (the interface is in French)

![Searching "a dragon in the snow", playback at the right timecode, then a dialogue search](docs/demo.gif)

| On 106 annotated queries | Recall@1 | Recall@5 | MRR | p50 latency |
|---|---|---|---|---|
| Image only (SigLIP 2) | 39% | 58% | 0.468 | |
| Dialogue only (BGE-M3 dense + sparse) | 42% | 44% | 0.429 | |
| **Hybrid (served by the site)** | **68%** | **92%** | **0.787** | **296 ms** on a VPS with no GPU |

Details, variants and limitations in [Evaluation](#evaluation) and on the
[Benchmarks page](https://frameseek.shuii.net/benchmarks/).

## Architecture

```mermaid
flowchart LR
    subgraph PC["Dev PC with GPU (offline)"]
        F[Film] --> S[PySceneDetect<br>shots + keyframes]
        F --> W[faster-whisper<br>timestamped lines]
        S --> SI[SigLIP 2<br>image vectors]
        W --> B[BGE-M3<br>dense + sparse]
    end
    subgraph VPS["VPS, 2 vCPUs, no GPU"]
        Q[Qdrant<br>shots + dialogue]
        A[FastAPI<br>ONNX int8 encoders]
        UI[SvelteKit]
    end
    SI -- frameseek publish --> Q
    B -- frameseek publish --> Q
    UI -- query --> A
    A -- 2 searches --> Q
    A -- RRF fusion into scenes --> UI
```

The heavy work (vision, transcription) runs once per film on the dev PC. The server only encodes
the query, twice: SigLIP 2 to search the keyframes, BGE-M3 to search the dialogue. Both rankings
are merged at the shot level, then neighbouring shots are grouped into scenes.

## Technical choices

- **SigLIP 2 over CLIP**: measured, not assumed. 58% vs 34% recall@5, and 59% vs 19% on French
  queries, which CLIP never saw in training.
- **BGE-M3 dense + sparse** for dialogue: a single multilingual model that captures both meaning
  (dense) and exact words (sparse). Sparse lifts mixed queries from 32% to 59%: proper nouns and
  rare words matter.
- **Reciprocal Rank Fusion** rather than summing scores: image and dialogue scores are not on the
  same scale, but ranks are. A threshold on dialogue matches is essential, otherwise off-topic
  lines push ahead of the right shot (recall@1 drops from 68% to 26%).
- **Index offline, serve on CPU**: Whisper and SigLIP on images need a GPU, but only once per
  film. In production, both query encoders run as ONNX int8 with weights memory-mapped from disk:
  ~450 MB of RAM for the same quality, on a 4 GB VPS shared with other projects.

## Layout

| Folder     | Contents                                                       |
|------------|----------------------------------------------------------------|
| `indexer/` | Offline indexing pipeline (shots, embeddings, Whisper) and CLI |
| `api/`     | FastAPI: `/api/search`, `/api/films`, thumbnails and videos    |
| `web/`     | SvelteKit + Tailwind front end (search, grid, timecoded player) |
| `eval/`    | Annotated query set and benchmark results                      |
| `deploy/`  | Production Compose file (VPS)                                  |

## Getting started

```sh
uv sync                    # Python 3.12 + dev dependencies
uv run pre-commit install
uv run pytest
docker compose up -d       # Qdrant on http://localhost:6333
```

Films go in `media/` (ignored by git) and are listed in [`corpus.toml`](corpus.toml).

## Indexing (PC with an NVIDIA GPU)

```sh
uv sync --group indexer    # CUDA torch, SigLIP 2, Whisper, BGE-M3
uv run frameseek index     # the whole corpus; `frameseek index sintel` for a single film
```

Each step (shots, keyframes, SigLIP 2, transcription, dialogue windows, BGE-M3) is cached in
`data/index/<file hash>/`: an interrupted run resumes where it stopped, and re-running an indexed
film only sends it to Qdrant again. The last step writes a 720p MP4 copy of each film that plays
in every browser.

## Running the demo locally

```sh
(cd web && npm install && npm run build)   # static front end in web/build
uv run uvicorn main:app --app-dir api      # API + front end on http://localhost:8000
```

To work on the front end: `npm run dev` in `web/` (it proxies `/api`, `/thumbs` and `/media` to
the API on port 8000).

A query is encoded twice: SigLIP 2 searches the keyframes, BGE-M3 (dense + sparse) the dialogue.
Each line of dialogue is attached to the shots it overlaps, both rankings are merged with RRF at
the shot level, then neighbouring shots from the same film are grouped into scenes.

## Deployment

The VPS has no GPU: indexing happens on the dev PC, and the server only encodes queries and
queries Qdrant. Both query encoders run on CPU as ONNX int8 (`frameseek export-onnx`, about 1.1 GB
of weights memory-mapped from disk, ~450 MB of private RAM). The export checks that they stay
faithful to torch (cosine ≥ 0.98), and the hybrid search keeps its 92% recall@5.

```sh
uv run frameseek export-onnx                    # CPU encoders in data/models/
git tag v0.1.0 && git push --tags               # CI: image ghcr.io/shuigami/frameseek
uv run frameseek publish --host user@server     # index, videos, models, then restart
```

`publish` only sends new or changed files (ssh + tar), including each film's vectors (5 MB in
total), rebuilds the Qdrant collections on the server and restarts the app. On the server the demo
runs in `/srv/frameseek` (create it once, owned by the ssh user) from
[`deploy/compose.yml`](deploy/compose.yml), behind a shared Caddy. The API allows 30 searches per
minute per IP and caches the last 512 queries.

## Evaluation

```sh
uv run frameseek eval                    # every variant
uv run frameseek eval --config hybrid    # a single one
```

106 annotated queries ([`eval/queries.jsonl`](eval/queries.jsonl)): 47 visual, 37 dialogue,
22 mixed, 32 of them in French. A query counts as a hit at rank *k* if one of the first *k*
scenes is in the right film and overlaps the expected moment. Full results in
[`eval/results/`](eval/results/) and on the site's Benchmarks page.

| Variant | Recall@1 | Recall@5 | Recall@10 | MRR | p50 latency |
|---|---|---|---|---|---|
| Image only (SigLIP 2) | 39% | 58% | 64% | 0.468 | 24 ms |
| Image only (CLIP ViT-B/32) | 19% | 34% | 43% | 0.264 | — |
| Image only, 1 keyframe per shot | 39% | 57% | 62% | 0.467 | 23 ms |
| Dialogue only (dense) | 35% | 37% | 37% | 0.357 | 30 ms |
| Dialogue only (dense + sparse) | 42% | 44% | 44% | 0.429 | 30 ms |
| **Hybrid RRF (default)** | **68%** | **92%** | **94%** | **0.787** | **44 ms** |
| Hybrid without dialogue threshold | 26% | 88% | 97% | 0.487 | 46 ms |

Latency measured on an RTX 4060, query encoding included. In production, on a 2-vCPU VPS with no
GPU and the ONNX int8 encoders, the hybrid search keeps the same quality (92% recall@5, MRR 0.80)
and answers in **296 ms** at the median (p95 347 ms).

What this shows:
- **Fusion is where the gain comes from**: images find the visual queries (98% recall@5),
  dialogue finds the lines (89%), and the hybrid covers both (92% overall).
- **SigLIP 2 over CLIP**: 58% vs 34% recall@5, and 59% vs 19% in French, since CLIP only learned
  English.
- **BGE-M3 sparse helps mixed queries** (32% → 59%): exact words and proper nouns matter.
- **The dialogue threshold is essential**: without it, off-topic lines push ahead of the right
  shot and recall@1 drops from 68% to 26%.
- **Three keyframes per shot add almost nothing** on a corpus made mostly of short shots (58% vs
  57%).

Limitations: the queries were written from contact sheets and transcripts, which slightly favours
image search; the thresholds were tuned on this same set; with 106 queries, recall carries a
margin of roughly ±5 points.

## Media

The demo only uses openly licensed films.

| Film | Studio | License |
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

© Blender Foundation. The source and license of each file are in [`corpus.toml`](corpus.toml);
licenses for the recent films are those listed on their Wikimedia Commons pages.
