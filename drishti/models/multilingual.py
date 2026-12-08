"""Multilingual text encoder distilled into a trained DRISHTI model's text space (Phase 3).

A multilingual student (MuRIL: 17 Indian languages, native script and romanized) plus a linear projection
learns to map a Hindi, Kannada or romanized description to the same vector the English teacher gives the
original English description (Multilingual-CLIP recipe). The image side is untouched, so the student
searches the teacher's gallery features directly - no translation step at query time.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultilingualTextEncoder(nn.Module):
    def __init__(self, name: str = "google/muril-base-cased", embed_dim: int = 512, max_len: int = 128):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.name, self.max_len = name, max_len
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.encoder = AutoModel.from_pretrained(name)
        self.proj = nn.Linear(self.encoder.config.hidden_size, embed_dim)

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)           # mean over real tokens
        return F.normalize(self.proj(pooled), dim=-1)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        dev = self.proj.weight.device
        t = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        return self(t["input_ids"].to(dev), t["attention_mask"].to(dev))


def distill_loss(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 0.05) -> tuple[torch.Tensor, dict]:
    """Cosine distance to the teacher vector plus an in-batch contrastive term, so the student keeps the
    teacher's *ranking* (each text closest to its own teacher vector), not just the rough direction.
    Both inputs are L2-normalised (B, D)."""
    cos = 1.0 - (student * teacher).sum(-1).mean()
    logits = student @ teacher.t() / temperature
    nce = F.cross_entropy(logits, torch.arange(len(student), device=student.device))
    return cos + nce, {"cos": float(cos.detach()), "nce": float(nce.detach())}


def save_student(model: MultilingualTextEncoder, path: str | Path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "name": model.name, "max_len": model.max_len,
                "embed_dim": model.proj.out_features, **extra}, path)


def load_student(path: str | Path, device="cpu") -> MultilingualTextEncoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MultilingualTextEncoder(ck["name"], ck["embed_dim"], ck["max_len"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()
