"""Indexation d'un film en étapes séparées.

Chaque étape écrit son résultat dans data/index/<film_id>/ (écriture atomique) et est sautée
si ce résultat existe déjà : on peut interrompre et relancer sans rien recalculer.
L'identifiant du film est un hash de son contenu, donc renommer le fichier ne réindexe rien.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("FRAMESEEK_DATA", "data"))
DARK_LUMA = 16  # luminance moyenne (0-255) sous laquelle une image clé est jugée noire
THUMB_WIDTH = 480  # assez pour SigLIP (384 px) et pour la grille du front


@dataclass
class Film:
    key: str
    file: Path
    title: str
    year: int | None = None
    license: str = ""
    source: str = ""


# --- fonctions pures (testées sans GPU) -------------------------------------------------


def keyframe_times(t_start: float, t_end: float, max_frames: int = 3, every: float = 5.0):
    """1 image pour un plan court, une de plus toutes les `every` secondes, `max_frames` au plus."""
    dur = t_end - t_start
    n = max(1, min(max_frames, 1 + int(dur // every)))
    return [t_start + dur * (k + 1) / (n + 1) for k in range(n)]


def dialogue_windows(
    words: list[dict],
    size: int = 3,
    stride: int = 2,
    sentence_gap: float = 1.5,
    block_gap: float = 8.0,
) -> list[dict]:
    """Fenêtres de `size` phrases qui se chevauchent de `size - stride` phrases.

    Une phrase se termine sur . ? ! ou sur un silence > sentence_gap. Aucune fenêtre ne
    traverse un silence > block_gap, pour qu'un résultat ne couvre pas une minute de film.
    Mots au format Whisper : {"w": " mot", "s": début, "e": fin}.
    """
    blocks: list[list[list[dict]]] = []  # blocs → phrases → mots
    sentence: list[dict] = []

    def close() -> None:
        if sentence:
            blocks[-1].append(sentence.copy())
            sentence.clear()

    prev_end = None
    for w in words:
        gap = None if prev_end is None else w["s"] - prev_end
        if gap is None or gap > block_gap:
            close()
            blocks.append([])
        elif gap > sentence_gap:
            close()
        sentence.append(w)
        prev_end = w["e"]
        if w["w"].strip().endswith((".", "?", "!", "…")):
            close()
    close()

    windows = []
    for sentences in blocks:
        for i in range(0, max(1, len(sentences) - size + stride), stride):
            ws = [w for s in sentences[i : i + size] for w in s]
            if ws:
                text = "".join(w["w"] for w in ws).strip()
                windows.append({"t_start": ws[0]["s"], "t_end": ws[-1]["e"], "text": text})
    return windows


# --- E/S ----------------------------------------------------------------------------------


def file_id(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, arr.astype(np.float32))
    tmp.replace(path)


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


# --- étapes ------------------------------------------------------------------------------


def detect_shots(path: Path, duration: float) -> list[list[float]]:
    from scenedetect import AdaptiveDetector, SceneManager, open_video

    sm = SceneManager()
    sm.add_detector(AdaptiveDetector())
    sm.detect_scenes(open_video(str(path)), show_progress=False)
    shots = [[s.seconds, e.seconds] for s, e in sm.get_scene_list()]
    return shots or [[0.0, duration]]  # aucune coupe détectée : un seul plan


def extract_keyframes(path: Path, shots: list[list[float]], thumbs: Path) -> list[dict]:
    """Images clés en JPEG 480 px ; les images noires (fondus, génériques) sont écartées."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    keyframes = []
    try:
        for i, (s, e) in enumerate(shots):
            for k, t in enumerate(keyframe_times(s, e)):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, img = cap.read()
                if not ok or cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() < DARK_LUMA:
                    continue
                h, w = img.shape[:2]
                img = cv2.resize(img, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), cv2.INTER_AREA)
                name = f"{i:04d}_{k}.jpg"
                cv2.imwrite(str(thumbs / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                keyframes.append({"shot": i, "t": round(t, 3), "file": name})
    finally:
        cap.release()
    return keyframes


def web_video(src: Path, out: Path) -> None:
    """MP4 H.264 720p + AAC, lisible partout ; faststart pour pouvoir démarrer au milieu."""
    import shutil

    nvenc = shutil.which("nvidia-smi") is not None
    codec = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "26"]
        if nvenc
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    )
    tmp = out.with_name(out.stem + ".tmp.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
         "-vf", "scale=-2:'min(720,ih)'", "-pix_fmt", "yuv420p", *codec,
         "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", str(tmp)],
        check=True,
    )  # fmt: skip
    tmp.replace(out)


def index_film(film: Film, log: Callable[[str], None] = print) -> str:
    """Indexe un film de bout en bout et renvoie son identifiant."""
    from . import encoders

    fid = file_id(film.file)
    d = DATA / "index" / fid
    (d / "thumbs").mkdir(parents=True, exist_ok=True)
    log(f"{film.title} → {fid}")

    def step(name: str, out: Path, fn: Callable[[], None]) -> None:
        if out.exists():
            log(f"  {name:<14} en cache")
            return
        t = time.time()
        fn()
        log(f"  {name:<14} {time.time() - t:6.1f} s")

    meta = {**vars(film), "file": str(film.file), "id": fid}
    step(
        "métadonnées",
        d / "meta.json",
        lambda: write_json(d / "meta.json", {**meta, "duration": probe_duration(film.file)}),
    )
    meta = read_json(d / "meta.json")

    step(
        "plans",
        d / "shots.json",
        lambda: write_json(d / "shots.json", detect_shots(film.file, meta["duration"])),
    )
    shots = read_json(d / "shots.json")

    step(
        "images clés",
        d / "keyframes.json",
        lambda: write_json(d / "keyframes.json", extract_keyframes(film.file, shots, d / "thumbs")),
    )
    keyframes = read_json(d / "keyframes.json")

    def siglip() -> None:
        save_npy(
            d / "siglip.npy",
            encoders.Siglip().images([d / "thumbs" / k["file"] for k in keyframes]),
        )
        encoders.free_gpu()

    step("siglip", d / "siglip.npy", siglip)

    def whisper() -> None:
        write_json(d / "transcript.json", encoders.transcribe(film.file))
        encoders.free_gpu()

    step("transcription", d / "transcript.json", whisper)
    transcript = read_json(d / "transcript.json")

    step(
        "fenêtres",
        d / "windows.json",
        lambda: write_json(d / "windows.json", dialogue_windows(transcript["words"])),
    )
    windows = read_json(d / "windows.json")

    def bge() -> None:
        dense, sparse = encoders.BgeM3().encode([w["text"] for w in windows])
        save_npy(d / "bge_dense.npy", dense)
        write_json(d / "bge_sparse.json", [{str(k): v for k, v in s.items()} for s in sparse])
        encoders.free_gpu()

    step("bge-m3", d / "bge_sparse.json", bge)  # écrit en dernier : sert de marqueur
    step("vidéo web", d / "video.mp4", lambda: web_video(film.file, d / "video.mp4"))

    t = time.time()
    n_shots, n_dialogue = upsert_dir(d)
    log(f"  {'qdrant':<14} {time.time() - t:6.1f} s  ({n_shots} images, {n_dialogue} fenêtres)")
    return fid


def upsert_dir(d: Path) -> tuple[int, int]:
    """Envoie à Qdrant un film déjà indexé, depuis ses fichiers de data/index/<id>/.

    Sert aussi sur le VPS (`frameseek restore`) : les vecteurs ne pèsent que quelques Mo, et
    reconstruire les collections évite les snapshots Qdrant (corrompus quand le stockage est
    un dossier Windows monté dans Docker).
    """
    from . import store

    return store.upsert_film(
        read_json(d / "meta.json"),
        read_json(d / "shots.json"),
        read_json(d / "keyframes.json"),
        np.load(d / "siglip.npy"),
        read_json(d / "windows.json"),
        np.load(d / "bge_dense.npy"),
        read_json(d / "bge_sparse.json"),
        read_json(d / "transcript.json")["language"],
    )
