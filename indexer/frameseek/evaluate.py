"""Évaluation : rejoue eval/queries.jsonl sur plusieurs variantes de la recherche.

Une requête est réussie au rang r si la r-ième scène renvoyée est dans le bon film et
chevauche un des intervalles attendus. Métriques : recall@1/5/10, MRR, latence p50/p95.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np

from .search import Config

CONFIGS: dict[str, tuple[str, Config]] = {
    "image": ("Image seule (SigLIP 2)", Config(dialogue=False)),
    "image_clip": ("Image seule (CLIP ViT-B/32)", Config(dialogue=False, image_model="clip")),
    "image_1kf": (
        "Image seule, 1 image clé par plan",
        Config(dialogue=False, first_keyframe_only=True),
    ),
    "dialogue_dense": ("Dialogue seul (dense)", Config(image=False, sparse=False)),
    "dialogue_hybrid": ("Dialogue seul (dense + sparse)", Config(image=False)),
    "hybrid": ("Hybride RRF (par défaut)", Config()),
    "hybrid_no_threshold": (
        "Hybride sans seuil sur les dialogues",
        Config(dense_min=0, sparse_min=0),
    ),
    "hybrid_dense_060": ("Hybride, seuil dense 0,60", Config(dense_min=0.60)),
    "hybrid_dense_070": ("Hybride, seuil dense 0,70", Config(dense_min=0.70)),
}
K = 10  # on regarde les 10 premières scènes


def load_queries(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def hit_rank(scenes: list[dict], targets: list[dict], film_ids: dict[str, str]) -> int | None:
    """Rang (0 = premier) de la première scène qui chevauche une cible, ou None."""
    for rank, sc in enumerate(scenes):
        for t in targets:
            if (
                sc["film_id"] == film_ids.get(t["film"])
                and sc["t_start"] < t["t_end"]
                and sc["t_end"] > t["t_start"]
            ):
                return rank
    return None


def metrics(ranks: list[int | None], latencies_ms: list[float]) -> dict:
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    out = {f"recall@{k}": sum(r < k for r in found) / n for k in (1, 5, 10)}
    out["mrr"] = sum(1 / (r + 1) for r in found) / n
    out["n"] = n
    if latencies_ms:
        out["latency_p50_ms"] = float(np.percentile(latencies_ms, 50))
        out["latency_p95_ms"] = float(np.percentile(latencies_ms, 95))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def run(searcher, queries: list[dict], cfg: Config) -> dict:
    film_ids = {m["key"]: fid for fid, m in searcher.films.items()}
    searcher.search(queries[0]["text"], K, cfg=cfg)  # chauffe : la 1re requête charge le GPU
    per_query = []
    for q in queries:
        r = searcher.search(q["text"], K, cfg=cfg)
        rank = hit_rank(r["scenes"], q["targets"], film_ids)
        per_query.append({"id": q["id"], "rank": rank, "took_ms": r["took_ms"]})

    def group(key: str) -> dict:
        return {
            v: metrics(
                [p["rank"] for p, q in zip(per_query, queries, strict=True) if q[key] == v], []
            )
            for v in sorted({q[key] for q in queries})
        }

    return {
        "metrics": metrics([p["rank"] for p in per_query], [p["took_ms"] for p in per_query]),
        "by_type": group("type"),
        "by_lang": group("lang"),
        "per_query": per_query,
    }


def hardware() -> str:
    """« GPU NVIDIA GeForce RTX 4060 » ou « CPU x86_64 » : ce qui fait la latence."""
    if os.environ.get("FRAMESEEK_MODELS"):  # encodeurs ONNX, sans torch (image de production)
        return f"CPU {platform.machine()} {os.cpu_count()} cœurs, encodeurs ONNX int8"
    import torch

    if torch.cuda.is_available():
        return f"GPU {torch.cuda.get_device_name(0)}"
    return f"CPU {platform.machine()}"


def evaluate(searcher, queries_path: Path, out_dir: Path, names: list[str], log=print) -> dict:
    queries = load_queries(queries_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update(
        date=date.today().isoformat(),
        queries=len(queries),
        hardware=hardware(),
    )
    summary.setdefault("configs", {})
    for name in names:
        label, cfg = CONFIGS[name]
        t = time.time()
        res = run(searcher, queries, cfg)
        (out_dir / f"{name}.json").write_text(
            json.dumps({"config": name, "label": label, **res}, ensure_ascii=False, indent=1)
            + "\n",
            encoding="utf-8",
        )
        summary["configs"][name] = {
            "label": label, **{k: res[k] for k in ("metrics", "by_type", "by_lang")}
        }  # fmt: skip
        m = res["metrics"]
        log(
            f"{label:<40} R@1 {m['recall@1']:.2f}  R@5 {m['recall@5']:.2f}  "
            f"R@10 {m['recall@10']:.2f}  MRR {m['mrr']:.3f}  p50 {m['latency_p50_ms']:.0f} ms"
            f"  ({time.time() - t:.0f} s)"
        )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return summary
