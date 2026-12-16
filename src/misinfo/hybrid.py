"""RoBERTa baseline and the gated-fusion hybrid.

The hybrid projects the [CLS] vector and the eight style features into the
same 256-d space, then mixes them with a learned per-dimension gate:

    s = proj_text(cls)        l = proj_style(features)
    g = sigmoid(W [s; l])     z = g * s + (1 - g) * l

so the model can decide, per article, how much to lean on wording versus
writing habits. Training lives in scripts/train_transformers.py; this file
only holds the model and the save/load/explain code the Space needs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from . import features

DEFAULT_BACKBONE = "roberta-base"


class GatedFusionModel(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_dim: int = 256, num_features: int = len(features.FEATURE_NAMES)):
        super().__init__()
        self.encoder = backbone
        enc_dim = backbone.config.hidden_size
        self.semantic_proj = nn.Sequential(
            nn.Linear(enc_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(0.3))
        self.linguistic_proj = nn.Sequential(
            nn.Linear(num_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(0.2))
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, input_ids=None, attention_mask=None, features=None, inputs_embeds=None, return_gate=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds)
        s = self.semantic_proj(out.last_hidden_state[:, 0, :])
        ling = self.linguistic_proj(features)
        g = self.gate(torch.cat([s, ling], dim=1))
        logits = self.classifier(g * s + (1.0 - g) * ling)
        return (logits, g) if return_gate else logits


class BaselineModel(nn.Module):
    """Plain encoder + linear head on [CLS]. Takes (and ignores) features so the
    training loop can treat both models the same way."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.encoder = backbone
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, 2)

    def forward(self, input_ids=None, attention_mask=None, features=None, inputs_embeds=None, return_gate=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds)
        logits = self.head(self.dropout(out.last_hidden_state[:, 0, :]))
        return (logits, None) if return_gate else logits


def build(kind: str, backbone_name: str = DEFAULT_BACKBONE, pretrained: bool = True) -> nn.Module:
    if pretrained:
        backbone = AutoModel.from_pretrained(backbone_name, add_pooling_layer=False)
    else:
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(backbone_name), add_pooling_layer=False)
    if kind == "hybrid":
        return GatedFusionModel(backbone)
    if kind == "baseline":
        return BaselineModel(backbone)
    raise ValueError(f"unknown model kind: {kind}")


# ---------------------------------------------------------------- save / load

def save(model: nn.Module, tokenizer, out_dir: str | Path, kind: str, backbone_name: str,
         feature_mean: np.ndarray, feature_scale: np.ndarray, max_len: int, metrics: Optional[Dict] = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tokenizer.save_pretrained(out)
    model.encoder.config.save_pretrained(out / "encoder_config")
    (out / "misinfo_config.json").write_text(json.dumps({
        "kind": kind,
        "backbone": backbone_name,
        "max_len": max_len,
        "feature_names": features.FEATURE_NAMES,
        "feature_mean": [float(x) for x in feature_mean],
        "feature_scale": [float(x) for x in feature_scale],
        "labels": {"0": "real", "1": "fake"},
        "metrics": metrics or {},
    }, indent=2))


class Predictor:
    """Loads a saved model directory (local path or Hugging Face repo id) and
    returns the same response shape as the in-browser model."""

    def __init__(self, path_or_repo: str, device: str = "cpu"):
        path = Path(path_or_repo)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(path_or_repo))
        self.cfg = json.loads((path / "misinfo_config.json").read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        enc_cfg = AutoConfig.from_pretrained(path / "encoder_config")
        backbone = AutoModel.from_config(enc_cfg, add_pooling_layer=False)
        self.model = GatedFusionModel(backbone) if self.cfg["kind"] == "hybrid" else BaselineModel(backbone)
        state = torch.load(path / "model.pt", map_location=device)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.mean = np.array(self.cfg["feature_mean"], dtype=np.float32)
        self.scale = np.array(self.cfg["feature_scale"], dtype=np.float32)

    @property
    def name(self) -> str:
        return f"{self.cfg['kind']} ({self.cfg['backbone']})"

    def analyze(self, content: str, top_k: int = 8) -> Dict:
        enc = self.tokenizer(content, truncation=True, max_length=self.cfg["max_len"],
                             return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        raw = features.extract(content)
        x = (np.array([raw[n] for n in features.FEATURE_NAMES], dtype=np.float32) - self.mean) / self.scale
        feats = torch.tensor(x[None, :], device=self.device, requires_grad=True)

        embed = self.model.encoder.get_input_embeddings()
        inputs_embeds = embed(enc["input_ids"]).detach().requires_grad_(True)
        logits, gate = self.model(attention_mask=enc["attention_mask"], features=feats,
                                  inputs_embeds=inputs_embeds, return_gate=True)
        margin = logits[0, 1] - logits[0, 0]
        margin.backward()
        p_fake = float(torch.softmax(logits.detach(), dim=-1)[0, 1])

        # gradient x input, summed over the embedding dim, then merged into words
        tok_scores = (inputs_embeds.grad[0] * inputs_embeds[0]).sum(-1).detach().cpu().numpy()
        words: Dict[str, float] = {}
        cur_word, cur_score, last_end = "", 0.0, -1
        for (start, end), sc in zip(offsets, tok_scores):
            if start == end:
                continue
            piece = content[start:end]
            if start == last_end and cur_word:
                cur_word += piece
                cur_score += float(sc)
            else:
                if cur_word.strip():
                    w = cur_word.strip().lower()
                    words[w] = words.get(w, 0.0) + cur_score
                cur_word, cur_score = piece, float(sc)
            last_end = end
        if cur_word.strip():
            w = cur_word.strip().lower()
            words[w] = words.get(w, 0.0) + cur_score
        words = {w: s for w, s in words.items() if any(c.isalnum() for c in w)}
        terms = sorted(({"term": w, "contribution": s} for w, s in words.items()),
                       key=lambda t: t["contribution"], reverse=True)

        style = []
        if feats.grad is not None and self.cfg["kind"] == "hybrid":
            contrib = (feats.grad[0] * feats[0]).detach().cpu().numpy()
        else:
            contrib = np.zeros(len(features.FEATURE_NAMES))
        for i, name in enumerate(features.FEATURE_NAMES):
            style.append({"name": name, "value": raw[name], "contribution": float(contrib[i])})

        return {
            "p_fake": p_fake,
            "label": "fake" if p_fake >= 0.5 else "real",
            "toward_fake": [t for t in terms if t["contribution"] > 0][:top_k],
            "toward_real": [t for t in reversed(terms) if t["contribution"] < 0][:top_k],
            "all_terms": terms,
            "style": style,
            "gate_text_share": float(gate.mean()) if gate is not None else None,
            "truncated": len(offsets) >= self.cfg["max_len"],
            "model": self.name,
        }
