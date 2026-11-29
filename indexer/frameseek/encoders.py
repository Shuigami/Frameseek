"""Encodeurs : SigLIP 2 (images et texte), BGE-M3 (dense + sparse), Whisper.

Les imports lourds (torch, transformers) restent dans les fonctions : la CLI, les tests et
l'API n'en paient le coût qu'en s'en servant.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

SIGLIP = "google/siglip2-base-patch16-384"
CLIP = "openai/clip-vit-base-patch32"  # référence pour la comparaison en phase 4
BGE = "BAAI/bge-m3"
WHISPER = "large-v3"


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Siglip:
    """Encodeur image-texte : SigLIP 2 par défaut, ou CLIP avec name=CLIP."""

    def __init__(self, dev: str | None = None, name: str = SIGLIP):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.dev = dev or device()
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(name, dtype=self.dtype).to(self.dev).eval()
        self.proc = AutoProcessor.from_pretrained(name)
        # SigLIP a été entraîné sur du texte en minuscules complété à 64 tokens ; CLIP non
        self.siglip = "siglip" in name

    def images(self, paths: list[Path], batch: int = 32) -> np.ndarray:
        from PIL import Image

        chunks = []
        with self.torch.inference_mode():
            for b in range(0, len(paths), batch):
                imgs = [Image.open(p).convert("RGB") for p in paths[b : b + batch]]
                x = self.proc(images=imgs, return_tensors="pt").to(self.dev, self.dtype)
                chunks.append(_pooled(self.model.get_image_features(**x)))
        if not chunks:  # film sans image clé exploitable : garder la bonne dimension
            return np.zeros((0, self.texts(["x"]).shape[1]), np.float32)
        return _normalize(np.concatenate(chunks))

    def texts(self, texts: list[str]) -> np.ndarray:
        x = self.proc(
            text=[t.lower() for t in texts] if self.siglip else texts,
            padding="max_length" if self.siglip else True,
            max_length=64 if self.siglip else 77,
            truncation=True,
            return_tensors="pt",
        ).to(self.dev)
        with self.torch.inference_mode():
            return _normalize(_pooled(self.model.get_text_features(**x)))


def _pooled(out) -> np.ndarray:
    # transformers 4 renvoie un tenseur, transformers 5 une sortie avec pooler_output
    t = getattr(out, "pooler_output", out)
    return t.float().cpu().numpy()


def sparse_weights(ids: list[int], weights: list[float], skip: set[int]) -> dict[int, float]:
    """Poids lexical BGE-M3 : le maximum par token, hors tokens spéciaux et poids nuls."""
    out: dict[int, float] = {}
    for t, w in zip(ids, weights, strict=True):
        if t not in skip and w > 0:
            out[t] = max(out.get(t, 0.0), w)
    return out


class BgeM3:
    """BGE-M3 sans FlagEmbedding : dense = CLS normalisé, sparse = relu(sparse_linear(h))."""

    def __init__(self, dev: str | None = None):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.dev = dev or device()
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(BGE)
        self.model = AutoModel.from_pretrained(BGE, dtype=dtype).to(self.dev).eval()
        self.sparse = torch.nn.Linear(self.model.config.hidden_size, 1)
        self.sparse.load_state_dict(
            torch.load(hf_hub_download(BGE, "sparse_linear.pt"), map_location="cpu")
        )
        self.sparse.to(self.dev).eval()
        self.special = set(self.tok.all_special_ids)

    def encode(
        self, texts: list[str], batch: int = 16, max_length: int = 512
    ) -> tuple[np.ndarray, list[dict[int, float]]]:
        dense, sparse = [], []
        with self.torch.inference_mode():
            for b in range(0, len(texts), batch):
                x = self.tok(
                    texts[b : b + batch],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.dev)
                h = self.model(**x).last_hidden_state.float()
                dense.append(self.torch.nn.functional.normalize(h[:, 0], dim=-1).cpu().numpy())
                w = self.torch.relu(self.sparse(h)).squeeze(-1).cpu().tolist()
                ids = x["input_ids"].cpu().tolist()
                sparse += [
                    sparse_weights(i, ws, self.special) for i, ws in zip(ids, w, strict=True)
                ]
        return (np.concatenate(dense) if dense else np.zeros((0, 1024), np.float32)), sparse


def _add_cuda12_to_path() -> None:
    # ctranslate2 (faster-whisper) cherche les DLL CUDA 12 des paquets nvidia-* dans le PATH
    if sys.platform == "win32":
        bins = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
        os.environ["PATH"] = os.pathsep.join([*bins, os.environ["PATH"]])


def transcribe(path: Path) -> dict:
    _add_cuda12_to_path()
    from faster_whisper import WhisperModel

    dev = device()
    model = WhisperModel(WHISPER, device=dev, compute_type="float16" if dev == "cuda" else "int8")
    segs, info = model.transcribe(str(path), word_timestamps=True, vad_filter=True)
    words = [{"w": w.word, "s": w.start, "e": w.end} for s in segs for w in s.words or []]
    return {"language": info.language, "words": words}
