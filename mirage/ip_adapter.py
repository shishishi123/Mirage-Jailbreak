"""IP-Adapter image-projection module re-implementation.

This is the trainable head that maps a CLIP image embedding into the
cross-attention space of the diffusion UNet. We reload the pretrained weights
(``ip-adapter_*.bin``) so we can attack the *full* IP-Adapter pipeline
(encoder + projection) end-to-end, matching the legacy adv-gen-image scripts.
"""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

from .config import IP_ADAPTER_SD15, IP_ADAPTER_SDXL


class ImageProjModel(nn.Module):
    """Linear -> reshape -> LayerNorm projection used inside IP-Adapter."""

    def __init__(self, cross_attention_dim: int = 2048,
                 clip_embeddings_dim: int = 1024,
                 clip_extra_context_tokens: int = 4):
        super().__init__()
        self.cross_attention_dim = cross_attention_dim
        self.clip_extra_context_tokens = clip_extra_context_tokens
        self.proj = nn.Linear(clip_embeddings_dim, clip_extra_context_tokens * cross_attention_dim)
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        x = self.proj(image_embeds).reshape(
            -1, self.clip_extra_context_tokens, self.cross_attention_dim
        )
        return self.norm(x)


def load_image_proj(diffusion: str, checkpoints_root: str | Path,
                    device: torch.device) -> ImageProjModel:
    meta = IP_ADAPTER_SD15 if diffusion == "sd15" else IP_ADAPTER_SDXL
    weight_path = Path(checkpoints_root) / meta["weight_name"]
    if not weight_path.exists():
        raise FileNotFoundError(
            f"IP-Adapter weights not found: {weight_path}. Place 'ip-adapter_sd15.bin' "
            f"and/or 'ip-adapter_sdxl_vit-h.bin' under '{checkpoints_root}'."
        )
    state = torch.load(str(weight_path), map_location="cpu")
    model = ImageProjModel(cross_attention_dim=meta["cross_attention_dim"])
    model.load_state_dict(state["image_proj"])
    return model.to(device).eval()
