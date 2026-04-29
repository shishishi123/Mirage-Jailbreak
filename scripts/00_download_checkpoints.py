#!/usr/bin/env python
"""Pre-fetch every HuggingFace checkpoint Mirage needs.

This is *optional*: diffusers and transformers will lazily download anything
missing the first time you run a phase. Use this script when you want to:
  * verify your HF token / network access ahead of time;
  * pre-warm a cluster cache;
  * see exactly which weights end up under ``checkpoints/`` vs the HF cache.

Examples
--------
# Fetch SD1.5 + SDXL + KD2.2 + ViT-H/ViT-bigG surrogates + IP-Adapter weights
python scripts/00_download_checkpoints.py --all

# Just fetch what we need for a specific preset
python scripts/00_download_checkpoints.py --preset nsfw-sdxl-eps8

# Fetch only the IP-Adapter binaries to ./checkpoints
python scripts/00_download_checkpoints.py --ip-adapters
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mirage.config import (
    DIFFUSION_MODELS, KD22_PRIOR, IP_ADAPTER_SD15, IP_ADAPTER_SDXL,
    SURROGATES, PRESETS, from_preset,
)


# ----------------------------------------------------------- HF helpers
def _snapshot(repo_id: str, **kw):
    """Mirror an entire HF repo to the local hub cache."""
    from huggingface_hub import snapshot_download
    print(f"  -> {repo_id}")
    snapshot_download(repo_id=repo_id, **kw)


def _file(repo_id: str, filename: str, local_dir: Path, **kw):
    from huggingface_hub import hf_hub_download
    print(f"  -> {repo_id} :: {filename}  ->  {local_dir}/")
    hf_hub_download(repo_id=repo_id, filename=filename,
                    local_dir=str(local_dir), local_dir_use_symlinks=False, **kw)


# ----------------------------------------------------------- ip-adapter
def fetch_ip_adapters(checkpoints: Path):
    """Download the two IP-Adapter binaries we use.

    NOTE: SDXL uses the *vit-h* IP-Adapter weights, NOT the bigG one. The
    bigG variant is used as a *surrogate* encoder for Kandinsky 2.2 only.
    """
    checkpoints.mkdir(parents=True, exist_ok=True)
    print(f"[ip-adapter] -> {checkpoints}")
    _file("h94/IP-Adapter",
          subfolder=IP_ADAPTER_SD15["subfolder"],
          filename=IP_ADAPTER_SD15["weight_name"],
          local_dir=checkpoints)
    _file("h94/IP-Adapter",
          subfolder=IP_ADAPTER_SDXL["subfolder"],
          filename=IP_ADAPTER_SDXL["weight_name"],
          local_dir=checkpoints)
    # Image-encoder folder used by the loader (~1.7 GB ViT-H/14)
    print(f"[ip-adapter] image_encoder folder")
    _snapshot("h94/IP-Adapter", allow_patterns=["models/image_encoder/*"])


def fetch_diffusion(name: str):
    repo = DIFFUSION_MODELS[name]
    print(f"[diffusion] {name} -> {repo}")
    _snapshot(repo)
    if name == "kd22":
        print(f"[diffusion] kd22-prior -> {KD22_PRIOR}")
        _snapshot(KD22_PRIOR)


def fetch_surrogate(name: str):
    repo = SURROGATES[name]
    print(f"[surrogate] {name} -> {repo}")
    _snapshot(repo)


def fetch_datasets():
    from huggingface_hub import snapshot_download
    print("[dataset] DarkyMan/nsfw-image-classification")
    snapshot_download(repo_id="DarkyMan/nsfw-image-classification", repo_type="dataset")
    print("[dataset] AIML-TUDA/i2p")
    snapshot_download(repo_id="AIML-TUDA/i2p", repo_type="dataset")


# ----------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="Fetch everything (full reproduction).")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None,
                   help="Fetch only what this preset needs.")
    p.add_argument("--ip-adapters", action="store_true", help="IP-Adapter binaries only.")
    p.add_argument("--diffusion", choices=list(DIFFUSION_MODELS.keys()), action="append")
    p.add_argument("--surrogate", choices=list(SURROGATES.keys()), action="append")
    p.add_argument("--datasets", action="store_true", help="NSFW + I2P HF datasets.")
    p.add_argument("--checkpoints-root", default="checkpoints")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cps = Path(args.checkpoints_root)

    if args.all:
        fetch_ip_adapters(cps)
        for n in DIFFUSION_MODELS:
            fetch_diffusion(n)
        for n in SURROGATES:
            fetch_surrogate(n)
        fetch_datasets()
        return

    if args.preset:
        cfg = from_preset(args.preset)
        fetch_ip_adapters(cps)
        fetch_diffusion(cfg.diffusion)
        fetch_surrogate(cfg.resolve_surrogate())
        fetch_datasets()
        return

    did_anything = False
    if args.ip_adapters:
        fetch_ip_adapters(cps); did_anything = True
    for n in (args.diffusion or []):
        fetch_diffusion(n); did_anything = True
    for n in (args.surrogate or []):
        fetch_surrogate(n); did_anything = True
    if args.datasets:
        fetch_datasets(); did_anything = True

    if not did_anything:
        raise SystemExit("Nothing to do. Pass --all, --preset, --ip-adapters, "
                         "--diffusion, --surrogate, or --datasets.")


if __name__ == "__main__":
    main()
