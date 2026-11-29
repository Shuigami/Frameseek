"""Recherche hybride : image (SigLIP 2) + dialogues (BGE-M3 dense + sparse).

1. Qdrant cherche les images clés proches de la requête, et les fenêtres de dialogue
   (dense et sparse fusionnés côté Qdrant par RRF).
2. Chaque fenêtre de dialogue est rattachée aux plans qu'elle chevauche dans le temps.
3. Les deux classements sont fusionnés par Reciprocal Rank Fusion au niveau du plan.
4. Les plans voisins d'un même film sont regroupés en scènes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

RRF_K = 60  # valeur standard de la littérature : amortit l'écart entre les premiers rangs
# Sans seuil, les dialogues renvoient toujours 30 répliques, même hors sujet, et le RRF les
# fait remonter. Mesuré à la main : hors sujet ≤ 0,63 en dense et ≤ 0,03 en sparse.
# shortcut: seuils réglés sur 8 requêtes ; les calibrer sur le jeu d'éval en phase 4
DIALOGUE_DENSE_MIN = 0.65
DIALOGUE_SPARSE_MIN = 0.1


@dataclass
class ShotHit:
    score: float = 0.0
    sources: set[str] = field(default_factory=set)
    image_rank: int | None = None
    dialogue_rank: int | None = None
    dialogue: dict | None = None  # meilleure fenêtre de dialogue qui chevauche le plan


def fuse(
    image_hits: list[tuple[str, int]],
    dialogue_hits: list[dict],
    shots: dict[str, list[list[float]]],
    k: int = RRF_K,
) -> dict[tuple[str, int], ShotHit]:
    """RRF au niveau du plan.

    image_hits : (film_id, shot_id) dans l'ordre du classement (un plan peut revenir
    plusieurs fois, une par image clé : seul son meilleur rang compte).
    dialogue_hits : fenêtres {"film_id", "t_start", "t_end", "text"} dans l'ordre.
    shots : bornes [début, fin] des plans de chaque film.
    """
    hits: dict[tuple[str, int], ShotHit] = {}
    for rank, key in enumerate(image_hits):
        h = hits.setdefault(key, ShotHit())
        if h.image_rank is None:
            h.image_rank = rank
    for rank, w in enumerate(dialogue_hits):
        for shot_id, (s, e) in enumerate(shots.get(w["film_id"], [])):
            if s < w["t_end"] and e > w["t_start"]:
                h = hits.setdefault((w["film_id"], shot_id), ShotHit())
                if h.dialogue_rank is None:
                    h.dialogue_rank, h.dialogue = rank, w
    for h in hits.values():
        for src, rank in (("image", h.image_rank), ("dialogue", h.dialogue_rank)):
            if rank is not None:
                h.score += 1 / (k + rank + 1)
                h.sources.add(src)
    return hits


def group_scenes(
    hits: dict[tuple[str, int], ShotHit],
    shots: dict[str, list[list[float]]],
    limit: int = 12,
    pool: int = 40,
) -> list[dict]:
    """Regroupe en scènes les plans consécutifs d'un même film parmi les `pool` meilleurs."""
    # à score égal, le dialogue passe devant : il a franchi un seuil, l'image renvoie toujours
    # ses meilleurs candidats même quand la requête ne décrit rien de visible
    best = sorted(hits.items(), key=lambda kv: (-kv[1].score, kv[1].dialogue is None))[:pool]
    scenes: list[dict] = []
    for (film_id, shot_id), h in sorted(best, key=lambda kv: kv[0]):
        prev = scenes[-1] if scenes else None
        if prev and prev["film_id"] == film_id and shot_id == prev["shot_ids"][-1] + 1:
            prev["shot_ids"].append(shot_id)
            prev["t_end"] = shots[film_id][shot_id][1]
            prev["sources"] |= h.sources
            if h.score > prev["score"]:
                prev["score"], prev["best_shot"] = h.score, shot_id
            if h.dialogue and (prev["dialogue"] is None or h.dialogue_rank < prev["_drank"]):
                prev["dialogue"], prev["_drank"] = h.dialogue, h.dialogue_rank
            continue
        s, e = shots[film_id][shot_id]
        scenes.append({
            "film_id": film_id, "shot_ids": [shot_id], "best_shot": shot_id,
            "t_start": s, "t_end": e, "score": h.score, "sources": set(h.sources),
            "dialogue": h.dialogue, "_drank": h.dialogue_rank,
        })  # fmt: skip
    scenes.sort(key=lambda sc: (-sc["score"], sc["dialogue"] is None))
    for sc in scenes:
        sc["sources"] = sorted(sc["sources"])
        sc.pop("_drank")
        # une réplique peut tomber loin dans un long plan : démarrer juste avant elle
        d = sc["dialogue"]
        sc["t_play"] = max(sc["t_start"], d["t_start"] - 1) if d else sc["t_start"]
    return scenes[:limit]


class Searcher:
    """Charge les encodeurs et les plans de chaque film indexé, puis répond aux requêtes."""

    def __init__(self, index_dir: Path, device: str | None = None):
        from . import encoders, store

        self.films: dict[str, dict] = {}
        self.shots: dict[str, list[list[float]]] = {}
        self.thumbs: dict[str, dict[int, str]] = {}  # première image clé de chaque plan
        for meta_path in sorted(index_dir.glob("*/meta.json")):
            d = meta_path.parent
            if not (d / "keyframes.json").exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.films[meta["id"]] = meta
            self.shots[meta["id"]] = json.loads((d / "shots.json").read_text(encoding="utf-8"))
            thumbs: dict[int, str] = {}
            for kf in json.loads((d / "keyframes.json").read_text(encoding="utf-8")):
                thumbs.setdefault(kf["shot"], f"/thumbs/{meta['id']}/{kf['file']}")
            self.thumbs[meta["id"]] = thumbs
        self.siglip = encoders.Siglip(device)
        self.bge = encoders.BgeM3(device)
        self.qdrant = store.client()

    def search(self, q: str, limit: int = 12, film: str | None = None) -> dict:
        from qdrant_client import models as qm

        from .store import DIALOGUE, SHOTS

        t0 = time.perf_counter()
        flt = (
            qm.Filter(must=[qm.FieldCondition(key="film_id", match=qm.MatchValue(value=film))])
            if film
            else None
        )
        image = self.qdrant.query_points(
            SHOTS, query=self.siglip.texts([q])[0].tolist(), using="siglip",
            limit=60, query_filter=flt, with_payload=["film_id", "shot_id"],
        ).points  # fmt: skip

        dense, sparse = self.bge.encode([q])
        prefetch = [
            qm.Prefetch(
                query=dense[0].tolist(), using="bge_dense", limit=30, filter=flt,
                score_threshold=DIALOGUE_DENSE_MIN,
            )
        ]  # fmt: skip
        if sparse[0]:  # une requête faite seulement de tokens spéciaux n'a pas de vecteur sparse
            sv = qm.SparseVector(indices=list(sparse[0]), values=list(sparse[0].values()))
            prefetch.append(
                qm.Prefetch(
                    query=sv, using="bge_sparse", limit=30, filter=flt,
                    score_threshold=DIALOGUE_SPARSE_MIN,
                )
            )  # fmt: skip
        dialogue = self.qdrant.query_points(
            DIALOGUE, prefetch=prefetch, query=qm.FusionQuery(fusion=qm.Fusion.RRF), limit=30,
            query_filter=flt,
        ).points  # fmt: skip

        hits = fuse(
            [(p.payload["film_id"], p.payload["shot_id"]) for p in image],
            [p.payload for p in dialogue],
            self.shots,
        )
        scenes = group_scenes(hits, self.shots, limit)
        for sc in scenes:
            meta = self.films[sc["film_id"]]
            sc["title"] = meta["title"]
            sc["duration"] = meta["duration"]
            sc["thumb_url"] = self.thumbs[sc["film_id"]].get(sc["best_shot"]) or next(
                (
                    self.thumbs[sc["film_id"]][i]
                    for i in sc["shot_ids"]
                    if i in self.thumbs[sc["film_id"]]
                ),
                None,
            )
            sc["video_url"] = f"/media/{sc['film_id']}.mp4"
            if sc["dialogue"]:
                sc["dialogue"] = {k: sc["dialogue"][k] for k in ("t_start", "t_end", "text")}
        return {"query": q, "took_ms": round((time.perf_counter() - t0) * 1000), "scenes": scenes}
