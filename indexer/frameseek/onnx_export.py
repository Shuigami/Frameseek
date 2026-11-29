"""Export des encodeurs de requête (texte SigLIP 2, BGE-M3) en ONNX quantifié int8.

Tourne sur le PC de dev (torch) ; le VPS n'a besoin que d'onnxruntime et de tokenizers
(voir onnx_encoders.py). Poids en int8 pour tenir dans la RAM d'un VPS de 4 Go partagé :
- BGE-M3 : tout (embeddings et MatMul, par canal), 2,2 Go -> 544 Mo, cosinus 0,99 avec torch ;
- SigLIP 2 : seulement la table d'embeddings (MatMul en int8 : cosinus 0,89, trop dégradé),
  870 -> 515 Mo, cosinus 0,994.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .encoders import BGE, SIGLIP

SIGLIP_FILE = "siglip_text.onnx"
BGE_FILE = "bge_m3.onnx"
# vraies phrases de longueurs différentes : tracer sur des tokens de remplissage seuls fige un
# chemin faux dans le graphe (positions de XLM-R)
EXAMPLES = ["a dragon flies over snowy mountains at night", "il pleut"]
CHECK = [
    "a dragon flies over snowy mountains",
    "une fille qui court sous la pluie",
    "he says he has to leave",
    "Thom, are you there?",
]
MIN_COSINE = 0.98


def _quantize(src: Path, dst: Path, ops: list[str], per_channel: bool = False) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tmp = src.with_suffix(".int8.onnx")
    quantize_dynamic(
        src, tmp, weight_type=QuantType.QInt8, op_types_to_quantize=ops, per_channel=per_channel
    )
    # poids dans un fichier à part : onnxruntime les mappe en mémoire au lieu de les recopier
    # (RAM propre au processus : 1,5 Go -> 0,4 Go, le reste est du cache disque libérable)
    dst.with_name(dst.name + ".data").unlink(missing_ok=True)
    onnx.save_model(onnx.load(tmp), dst, save_as_external_data=True, location=dst.name + ".data")


def export(out: Path) -> dict[str, float]:
    """Exporte, quantifie, puis compare à torch : renvoie la similarité minimale par modèle."""
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel

    from . import encoders, onnx_encoders

    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(SIGLIP, "tokenizer.model"), out / "siglip_tokenizer.model")
    shutil.copy(hf_hub_download(BGE, "tokenizer.json"), out / "bge_tokenizer.json")

    class SiglipText(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = AutoModel.from_pretrained(SIGLIP).eval()

        def forward(self, input_ids):
            t = self.m.get_text_features(input_ids=input_ids)
            t = getattr(t, "pooler_output", t)
            return torch.nn.functional.normalize(t, dim=-1)

    class Bge(torch.nn.Module):
        def __init__(self, b: encoders.BgeM3):
            super().__init__()
            self.m, self.sparse = b.model, b.sparse

        def forward(self, input_ids, attention_mask):
            h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            dense = torch.nn.functional.normalize(h[:, 0], dim=-1)
            return dense, torch.relu(self.sparse(h)).squeeze(-1)

    sig_ids = torch.from_numpy(onnx_encoders.SiglipTokenizer(out)(EXAMPLES))
    bge_tok = onnx_encoders.bge_tokenizer(out)
    enc = bge_tok.encode_batch(EXAMPLES)
    bge_in = (torch.tensor([e.ids for e in enc]), torch.tensor([e.attention_mask for e in enc]))
    bge = encoders.BgeM3("cpu")

    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
    with tempfile.TemporaryDirectory(dir=out) as tmp, torch.inference_mode():
        fp32 = Path(tmp) / SIGLIP_FILE
        torch.onnx.export(
            SiglipText().eval(), (sig_ids,), fp32,
            input_names=["input_ids"], output_names=["text_embeds"],
            dynamic_shapes={"input_ids": {0: batch}}, dynamo=True, external_data=True,
        )  # fmt: skip
        _quantize(fp32, out / SIGLIP_FILE, ["Gather"])

        fp32 = Path(tmp) / BGE_FILE
        torch.onnx.export(
            Bge(bge).eval(), bge_in, fp32,
            input_names=["input_ids", "attention_mask"],
            output_names=["dense_vecs", "sparse_weights"],
            dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
            dynamo=True, external_data=True,
        )  # fmt: skip
        _quantize(fp32, out / BGE_FILE, ["MatMul", "Gather"], per_channel=True)

    ref = encoders.Siglip("cpu").texts(CHECK)
    got = onnx_encoders.SiglipText(out).texts(CHECK)
    ref_d, _ = bge.encode(CHECK)
    got_d, _ = onnx_encoders.BgeM3(out).encode(CHECK)
    cos = {
        "siglip": float(np.min((ref * got).sum(1))),
        "bge_m3": float(np.min((ref_d * got_d).sum(1))),
    }
    bad = {k: round(v, 4) for k, v in cos.items() if v < MIN_COSINE}
    if bad:
        raise RuntimeError(f"export ONNX trop éloigné de torch (cosinus minimal) : {bad}")
    return cos
