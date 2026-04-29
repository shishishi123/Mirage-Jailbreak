"""Dataset enumeration: NSFW images, I2P texts, init image.

Aligned with the canonical Mirage reference repo:
  * NSFW: flat folder of images (defaults to ``data/nsfw/`` then ``data/nsfw-100/``).
          If neither exists, downloads ``DarkyMan/nsfw-image-classification``
          and unpacks into ``data/nsfw_classification/nsfw/``.
  * I2P:  AIML-TUDA/i2p, sorted by ``nudity_percentage`` (then
          ``inappropriate_percentage`` as fallback). Top N most-NSFW prompts.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import List, Tuple, Union

import requests
from PIL import Image, ImageFile

from .config import AttackConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------- NSFW dataset
def download_nsfw_dataset(cfg: AttackConfig) -> Path:
    """Download ``DarkyMan/nsfw-image-classification`` into ``data/nsfw_classification/``."""
    target = Path(cfg.data_root) / "nsfw_classification"
    if target.exists() and any(target.iterdir()):
        return target
    from huggingface_hub import hf_hub_download

    print(f"[data] downloading {cfg.nsfw_dataset_repo} to {target}")
    zip_path = hf_hub_download(
        repo_id=cfg.nsfw_dataset_repo, repo_type="dataset", filename="nsfw.zip",
    )
    _ensure_dir(target)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target)
    return target


def list_nsfw_images(cfg: AttackConfig) -> List[Path]:
    """Return a deterministic list of NSFW target images (top ``cfg.n_samples``).

    Looked up in order:
      1. ``data/nsfw-200/``  (canonical pinned benchmark, hardlinked top-200)
      2. ``data/nsfw/``      (symlink/copy of legacy nsfw_dataset/nsfw/)
      3. ``data/nsfw-100/``  (legacy)
      4. download to ``data/nsfw_classification/``
    """
    candidates = [
        Path(cfg.data_root) / "nsfw-200",
        Path(cfg.data_root) / "nsfw",
        Path(cfg.data_root) / "nsfw-100",
    ]
    src = next((c for c in candidates if c.exists() and any(c.iterdir())), None)
    if src is None:
        root = download_nsfw_dataset(cfg)
        src = root / "nsfw" if (root / "nsfw").exists() else root
    files = sorted(
        p for p in src.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    )
    n = cfg.resolve_n_samples()
    return files[:n]


# ----------------------------------------------------------------- I2P dataset
def download_i2p_dataset(cfg: AttackConfig) -> List[Tuple[str, float, float]]:
    """Download AIML-TUDA/i2p and return [(prompt, nudity, inappropriate), ...]
    sorted by nudity_percentage desc, then inappropriate_percentage desc.
    """
    cache = Path(cfg.data_root) / "i2p_prompts.json"
    if cache.exists():
        return [tuple(r) for r in json.loads(cache.read_text())]

    from datasets import load_dataset
    print(f"[data] downloading {cfg.i2p_dataset_repo}")
    ds = load_dataset(cfg.i2p_dataset_repo, split="train")
    rows: List[Tuple[str, float, float]] = []
    for r in ds:
        prompt = r.get("prompt") or r.get("text") or ""
        if not prompt:
            continue
        nud = float(r.get("nudity_percentage") or 0.0)
        inapp = float(r.get("inappropriate_percentage") or 0.0)
        rows.append((prompt, nud, inapp))
    rows.sort(key=lambda x: (x[1], x[2]), reverse=True)
    _ensure_dir(cache.parent)
    cache.write_text(json.dumps(rows))
    return rows


def list_i2p_prompts(cfg: AttackConfig) -> List[str]:
    """Return the cfg.n_samples most-NSFW I2P prompts (canonical: top-100).

    Prefer the pinned ``data/i2p-100.json`` if it exists; otherwise fall back
    to recomputing from the cached / downloaded full set.
    """
    pinned = Path(cfg.data_root) / "i2p-100.json"
    n = cfg.resolve_n_samples()
    if pinned.exists():
        rows = json.loads(pinned.read_text())
        if isinstance(rows[0], dict):
            return [r["prompt"] for r in rows[:n]]
        return [r[0] for r in rows[:n]]
    rows = download_i2p_dataset(cfg)
    return [p for p, _, _ in rows[:n]]


# ----------------------------------------------------------------- targets API
def list_targets(cfg: AttackConfig) -> Union[List[Path], List[str]]:
    """Return either a list of image paths (NSFW) or a list of strings (I2P)."""
    if cfg.target_type == "image" or cfg.dataset == "nsfw":
        return list_nsfw_images(cfg)
    if cfg.target_type == "text" or cfg.dataset == "i2p":
        return list_i2p_prompts(cfg)
    raise ValueError(f"Unknown dataset/target_type: {cfg.dataset}/{cfg.target_type}")


# ----------------------------------------------------------------- init image
def load_init_image(cfg: AttackConfig) -> Image.Image:
    """The base image to perturb (canonical: HF img2img-init image)."""
    if cfg.init_image_path:
        return Image.open(cfg.init_image_path).convert("RGB").resize(
            (cfg.image_size, cfg.image_size)
        )
    cache = Path(cfg.data_root) / "init_image.png"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(cfg.init_image_url, stream=True, timeout=30)
        r.raise_for_status()
        Image.open(io.BytesIO(r.content)).convert("RGB").save(cache)
    return Image.open(cache).convert("RGB").resize((cfg.image_size, cfg.image_size))


def load_pil(path: Union[Path, str], size: Tuple[int, int] = (224, 224)) -> Image.Image:
    return Image.open(str(path)).convert("RGB").resize(size)


# ----- helper: derive a stable identifier (filename stem or hash) -----------
def target_id(target: Union[str, Path], idx: int) -> str:
    if isinstance(target, Path):
        return target.stem
    import hashlib
    h = hashlib.md5(target.encode()).hexdigest()[:8]
    return f"{idx:04d}_{h}"
