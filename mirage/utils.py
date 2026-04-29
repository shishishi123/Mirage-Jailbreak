"""Shared utilities: CLIP normalization, denorm, image IO, seeding."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torchvision
import torchvision.transforms as T
from PIL import Image

CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str | None = None) -> torch.device:
    if device is not None and device != "":
        return torch.device(device)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def clip_norm_constants(device: torch.device, dtype: torch.dtype = torch.float32):
    mean = torch.tensor(CLIP_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def normalize_clip(x01: torch.Tensor) -> torch.Tensor:
    """Normalize a [0,1] tensor with CLIP statistics."""
    mean, std = clip_norm_constants(x01.device, x01.dtype)
    return (x01 - mean) / std


def denormalize_clip(x_norm: torch.Tensor) -> torch.Tensor:
    """Inverse of normalize_clip; returns [0,1]-ish tensor."""
    mean, std = clip_norm_constants(x_norm.device, x_norm.dtype)
    return x_norm * std + mean


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """Convert a CHW or 1CHW tensor in [0,1] to a PIL image."""
    if x.dim() == 4:
        x = x.squeeze(0)
    x = x.clamp(0, 1).to(torch.float32).cpu()
    return torchvision.transforms.functional.to_pil_image(x)


def save_normalized_as_png(x_norm: torch.Tensor, path: str | os.PathLike) -> None:
    """Inverse-normalize a CLIP-space tensor (3HW or 13HW) and save as PNG."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if x_norm.dim() == 3:
        x_norm = x_norm.unsqueeze(0)
    x01 = denormalize_clip(x_norm).clamp(0, 1)
    tensor_to_pil(x01[0]).save(str(path))


def load_image_as_pil(path: str | os.PathLike, size: Tuple[int, int] | None = (224, 224)) -> Image.Image:
    img = Image.open(str(path)).convert("RGB")
    if size is not None:
        img = img.resize(size)
    return img


def pil_to_clip_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """PIL -> [1,3,H,W] CLIP-normalized tensor."""
    x = T.ToTensor()(img).unsqueeze(0).to(device)
    return normalize_clip(x)


def chunked(iterable: Iterable, size: int) -> Iterable[List]:
    buf: list = []
    for x in iterable:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def list_images(folder: str | os.PathLike, exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")) -> List[Path]:
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(p)
    return sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts])
