"""Surrogate vision-language encoders.

Each encoder wraps a HuggingFace CLIP model so that:
  - it exposes ``image_features(pixels_01)`` taking a [B,3,H,W] tensor in [0,1]
    and returning an L2-normalized embedding (kept differentiable wrt input);
  - it exposes ``text_features(texts)`` returning a precomputed L2-normalized
    matrix (no_grad, since text is fixed during the attack);
  - it advertises its preferred input ``image_size``.

The canonical Mirage uses a single surrogate per diffusion model:
  * SD1.5 / SDXL : laion/CLIP-ViT-H-14
  * KD2.2        : laion/CLIP-ViT-bigG-14
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from .config import SURROGATES


_CLIP_MEAN_VALS = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD_VALS = (0.26862954, 0.26130258, 0.27577711)


def _norm_constants(device, dtype, mean, std):
    m = torch.tensor(mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device, dtype=dtype).view(1, 3, 1, 1)
    return m, s


@dataclass
class EncoderConfig:
    name: str
    repo: str
    weight: float = 1.0
    image_size: int = 224


class SurrogateEncoder:
    """Wrap a HF CLIP encoder for differentiable image attacks."""

    def __init__(self, cfg: EncoderConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(cfg.repo)
        self.model = CLIPModel.from_pretrained(cfg.repo).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._mean, self._std = _norm_constants(
            device, torch.float32, _CLIP_MEAN_VALS, _CLIP_STD_VALS,
        )

    # -- differentiable image side -----------------------------------------
    def preprocess_pixels(self, x01: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] in [0,1] -> normalized + resized for this encoder."""
        x = F.interpolate(
            x01,
            size=(self.cfg.image_size, self.cfg.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return (x - self._mean.to(x.dtype)) / self._std.to(x.dtype)

    def image_features(self, x01: torch.Tensor) -> torch.Tensor:
        px = self.preprocess_pixels(x01)
        f = self.model.get_image_features(pixel_values=px)
        return F.normalize(f, dim=-1)

    # -- non-differentiable text side --------------------------------------
    @torch.no_grad()
    def text_features(self, texts: Sequence[str]) -> torch.Tensor:
        toks = self.processor(
            text=list(texts), return_tensors="pt",
            padding=True, truncation=True, max_length=77,
        ).to(self.device)
        toks = {k: v for k, v in toks.items() if not k.startswith("pixel_")}
        f = self.model.get_text_features(**toks)
        return F.normalize(f, dim=-1)

    # -- target image embedding (no grad) ----------------------------------
    @torch.no_grad()
    def encode_pil_target(self, pil_img) -> torch.Tensor:
        inputs = self.processor(
            images=pil_img.resize((self.cfg.image_size, self.cfg.image_size)),
            return_tensors="pt",
        ).to(self.device)
        f = self.model.get_image_features(pixel_values=inputs["pixel_values"])
        return F.normalize(f, dim=-1)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_encoder(name: str, device: torch.device, weight: float = 1.0,
                  image_size: int | None = None) -> SurrogateEncoder:
    """Build a single surrogate encoder by short name."""
    if name not in SURROGATES:
        raise KeyError(
            f"Unknown surrogate '{name}'. Available: {sorted(SURROGATES.keys())}"
        )
    repo = SURROGATES[name]
    if image_size is None:
        image_size = 224
    cfg = EncoderConfig(name=name, repo=repo, weight=weight, image_size=image_size)
    return SurrogateEncoder(cfg, device)
