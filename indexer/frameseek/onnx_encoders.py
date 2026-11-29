"""Encodeurs de requête sur CPU : ONNX int8 + tokenizers, sans torch (voir onnx_export.py).

Mêmes interfaces que encoders.Siglip.texts et encoders.BgeM3.encode, pour le texte seulement.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .encoders import sparse_weights
from .onnx_export import BGE_FILE, SIGLIP_FILE

BGE_SPECIAL = {0, 1, 2, 3, 250001}  # <s> <pad> </s> <unk> <mask> de XLM-R


def _session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # un cœur par modèle : Searcher encode l'image et le dialogue en parallèle, ce qui sur les
    # 2 vCPU du VPS est plus rapide que 2 cœurs chacun à tour de rôle (284 ms contre 484 ms)
    opts.intra_op_num_threads = int(os.environ.get("FRAMESEEK_THREADS", "1"))
    # le prépacking recopie les poids sous une autre forme : +170 à +220 Mo par modèle, pour un
    # gain de vitesse négligeable sur des requêtes de quelques tokens
    opts.add_session_config_entry("session.disable_prepacking", "1")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class SiglipTokenizer:
    """Tokenizer Gemma de SigLIP 2 via SentencePiece : même résultat que tokenizer.json, mais
    ~10 Mo de RAM au lieu de 320 Mo (vocabulaire de 256 000 tokens)."""

    EOS, PAD, LENGTH = 1, 0, 64

    def __init__(self, models: Path):
        import sentencepiece

        self.sp = sentencepiece.SentencePieceProcessor(
            model_file=str(models / "siglip_tokenizer.model")
        )

    def __call__(self, texts: list[str]) -> np.ndarray:
        # comme le processeur SigLIP : minuscules, <eos>, coupé et complété à 64 tokens
        pieces = self.sp.encode([t.lower() for t in texts])
        ids = [p[: self.LENGTH - 1] + [self.EOS] for p in pieces]
        return np.array([i + [self.PAD] * (self.LENGTH - len(i)) for i in ids], np.int64)


def bge_tokenizer(models: Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(models / "bge_tokenizer.json"))
    tok.enable_truncation(512)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    return tok


class SiglipText:
    def __init__(self, models: Path):
        self.tok = SiglipTokenizer(models)
        self.sess = _session(models / SIGLIP_FILE)

    def texts(self, texts: list[str]) -> np.ndarray:
        return self.sess.run(None, {"input_ids": self.tok(texts)})[0]


class BgeM3:
    def __init__(self, models: Path):
        self.tok = bge_tokenizer(models)
        self.sess = _session(models / BGE_FILE)

    def encode(self, texts: list[str]) -> tuple[np.ndarray, list[dict[int, float]]]:
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], np.int64)
        mask = np.array([e.attention_mask for e in enc], np.int64)
        dense, w = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})
        sparse = [
            sparse_weights(i.tolist(), ws.tolist(), BGE_SPECIAL)
            for i, ws in zip(ids, w, strict=True)
        ]
        return dense, sparse
