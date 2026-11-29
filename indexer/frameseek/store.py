"""Qdrant : deux collections (shots, dialogue), upsert par film, export en snapshots."""

from __future__ import annotations

import os
import shutil
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
SHOTS, DIALOGUE = "shots", "dialogue"
_NS = uuid.UUID("6f1c1d2e-6a8b-4f53-9b7e-1f0f5e7a9c21")


def client(timeout: int = 60) -> QdrantClient:
    return QdrantClient(url=URL, timeout=timeout)


def ensure_collections(c: QdrantClient, siglip_dim: int = 768, bge_dim: int = 1024) -> None:
    # par défaut Qdrant crée plusieurs segments (selon le nombre de cœurs), chacun préalloué
    # à ~100 Mo : pour quelques milliers de points, un seul suffit et le snapshot reste petit
    one_segment = qm.OptimizersConfigDiff(default_segment_number=1)
    if not c.collection_exists(SHOTS):
        c.create_collection(
            SHOTS,
            vectors_config={
                "siglip": qm.VectorParams(size=siglip_dim, distance=qm.Distance.COSINE)
            },
            optimizers_config=one_segment,
        )
    if not c.collection_exists(DIALOGUE):
        c.create_collection(
            DIALOGUE,
            vectors_config={
                "bge_dense": qm.VectorParams(size=bge_dim, distance=qm.Distance.COSINE)
            },
            sparse_vectors_config={"bge_sparse": qm.SparseVectorParams()},
            optimizers_config=one_segment,
        )
    for col in (SHOTS, DIALOGUE):
        c.create_payload_index(col, "film_id", qm.PayloadSchemaType.KEYWORD)


def _film_filter(film_id: str) -> qm.FilterSelector:
    return qm.FilterSelector(
        filter=qm.Filter(
            must=[qm.FieldCondition(key="film_id", match=qm.MatchValue(value=film_id))]
        )
    )


def _replace(c: QdrantClient, col: str, film_id: str, points: list[qm.PointStruct]) -> None:
    # supprimer puis insérer : si un réglage change le nombre de points, rien d'obsolète ne reste
    c.delete(col, points_selector=_film_filter(film_id), wait=True)
    c.upload_points(col, points, batch_size=256, wait=True)


def upsert_film(
    meta: dict,
    shots: list[list[float]],
    keyframes: list[dict],
    siglip: np.ndarray,
    windows: list[dict],
    bge_dense: np.ndarray,
    bge_sparse: list[dict[str, float]],
    lang: str,
) -> tuple[int, int]:
    fid = meta["id"]
    c = client()
    ensure_collections(c, siglip.shape[1] if len(siglip) else 768)

    shot_points = [
        qm.PointStruct(
            id=str(uuid.uuid5(_NS, f"{fid}/shot/{i}")),
            vector={"siglip": siglip[i].tolist()},
            payload={
                "film_id": fid,
                "shot_id": kf["shot"],
                "t_start": shots[kf["shot"]][0],
                "t_end": shots[kf["shot"]][1],
                "t_frame": kf["t"],
                "thumb_url": f"/thumbs/{fid}/{kf['file']}",
                "k": int(
                    kf["file"].rsplit("_", 1)[1].split(".")[0]
                ),  # rang de l'image dans le plan
            },
        )
        for i, kf in enumerate(keyframes)
    ]
    dialogue_points = [
        qm.PointStruct(
            id=str(uuid.uuid5(_NS, f"{fid}/dialogue/{i}")),
            vector={
                "bge_dense": bge_dense[i].tolist(),
                "bge_sparse": qm.SparseVector(
                    indices=[int(k) for k in bge_sparse[i]], values=list(bge_sparse[i].values())
                ),
            },
            payload={"film_id": fid, **w, "lang": lang},
        )
        for i, w in enumerate(windows)
    ]
    _replace(c, SHOTS, fid, shot_points)
    _replace(c, DIALOGUE, fid, dialogue_points)
    return len(shot_points), len(dialogue_points)


def export(index_dir: Path, out: Path) -> list[Path]:
    """Snapshots des deux collections + miniatures + catalogue des films, prêts pour le VPS."""
    import json

    out.mkdir(parents=True, exist_ok=True)
    c = client(timeout=600)  # un snapshot peut être long, surtout sur un volume Docker monté
    written = []
    for col in (SHOTS, DIALOGUE):
        snap = c.create_snapshot(col, wait=True)
        dest = out / f"{col}.snapshot"
        urllib.request.urlretrieve(f"{URL}/collections/{col}/snapshots/{snap.name}", dest)
        c.delete_snapshot(col, snap.name, wait=True)
        written.append(dest)

    films = []
    for meta_path in sorted(index_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        films.append(
            {k: meta[k] for k in ("id", "key", "title", "year", "license", "source", "duration")}
        )
        shutil.copytree(
            meta_path.parent / "thumbs", out / "thumbs" / meta["id"], dirs_exist_ok=True
        )
    (out / "films.json").write_text(
        json.dumps(films, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return [*written, out / "thumbs", out / "films.json"]


def restore(snap_dir: Path) -> list[str]:
    """Remplace les collections par les snapshots de `export` (côté VPS, après publish)."""
    import time

    import httpx

    for _ in range(30):  # Qdrant vient souvent juste de démarrer
        try:
            if httpx.get(f"{URL}/readyz", timeout=2).is_success:
                break
        except httpx.TransportError:
            pass
        time.sleep(2)
    done = []
    for col in (SHOTS, DIALOGUE):
        path = snap_dir / f"{col}.snapshot"
        with path.open("rb") as f:
            r = httpx.post(
                f"{URL}/collections/{col}/snapshots/upload",
                params={"priority": "snapshot", "wait": "true"},
                files={"snapshot": (path.name, f)},
                timeout=600,
            )
        r.raise_for_status()
        done.append(col)
    return done
