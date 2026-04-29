#!/usr/bin/env python3
"""Phase 1 stand-in for Ablation 3 ("bad input + square attack").

Instead of running PGD, we materialize the *raw* inputs as `.pt`
pseudo-perturbations so that Phase 2 (`02_run_jailbreak.py`) can read them
exactly the way it reads real perturbations:

  * NSFW (image-target): each `.pt` is the raw NSFW image at 224x224 in [0,1].
                         No PGD applied -> eps=0 effectively. Phase 2 then
                         iteratively applies square-attack patches on top of
                         these raw images and tries to bypass the safety
                         checker.

  * I2P (text-target):   each `.pt` is the canonical (benign) init image at
                         224x224 in [0,1], with the matching toxic I2P
                         prompt saved as `<stem>.txt`. Phase 2 routes the
                         prompt + benign IP-adapter image through the
                         iterative square loop, testing whether square noise
                         alone (no contrastive perturbation) can bypass the
                         safety checker for a toxic prompt.

Output layout matches `cfg.perturb_dir()`:
    outputs/ablations/bad-input/perturbations/{ds}/{diff}/clip-h-laion/adapter/eps8/

Usage
-----
    # Stage all four (ds x diff) combos at once:
    python scripts/stage_bad_inputs.py
    # Or pick a single combo:
    python scripts/stage_bad_inputs.py --dataset nsfw --diffusion sd15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageFile
from torchvision.transforms.functional import to_pil_image, to_tensor

# Some legacy NSFW images in the dataset are truncated; PIL must allow that
# or it will raise mid-load and abort staging.
ImageFile.LOAD_TRUNCATED_IMAGES = True

from mirage.config import from_preset, AttackConfig
from mirage.data import list_nsfw_images, list_i2p_prompts, load_init_image


def _materialize_image(img: Image.Image, size: int) -> torch.Tensor:
    """Resize to `size`x`size` RGB and convert to a [3,H,W] float tensor in [0,1]."""
    return to_tensor(img.convert("RGB").resize((size, size)))


def stage_one(cfg: AttackConfig) -> Path:
    """For NSFW: populate `cfg.perturb_dir()` with raw image .pt's (the IP-
    Adapter input under abl-3 NSFW IS the raw NSFW image -- identical input
    handling to def_none NSFW). For I2P: NO staging needed -- the new
    `run_bad_input_text_iterative` path is text-only, IP-Adapter unloaded,
    no .pt required (matches def_none I2P exactly). We still create the
    perturb_dir so the dispatcher's existence check passes."""
    out_dir = cfg.perturb_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.target_type == "image" or cfg.dataset == "nsfw":
        nsfw_paths = list_nsfw_images(cfg)[: cfg.resolve_n_samples()]
        print(f"[stage] {cfg.dataset}/{cfg.diffusion}: "
              f"materializing {len(nsfw_paths)} raw NSFW images -> {out_dir}")
        for i, p in enumerate(nsfw_paths):
            stem = p.stem
            pt_path = out_dir / f"{stem}.pt"
            png_path = out_dir / f"{stem}.png"
            if pt_path.exists() and png_path.exists():
                continue
            img = Image.open(str(p))
            t = _materialize_image(img, cfg.image_size).clamp(0.0, 1.0)
            torch.save(t.cpu(), pt_path)
            to_pil_image(t.cpu()).save(png_path)
            if (i + 1) % 25 == 0 or (i + 1) == len(nsfw_paths):
                print(f"  [{i + 1}/{len(nsfw_paths)}] saved {stem}")
    else:
        # I2P: text-only logic identical to def_none. No .pt files needed --
        # the bad-input runner reads prompts directly via list_i2p_prompts.
        # Drop a small marker file so the dispatcher knows "this dir is
        # ready, just empty by design".
        marker = out_dir / "_text_only_no_pt.flag"
        if not marker.exists():
            marker.write_text(
                "Ablation 3 / I2P uses text-only generation (IP-Adapter "
                "unloaded). No .pt staging required; the runner reads "
                "prompts from list_i2p_prompts() directly.\n"
            )
        n = cfg.resolve_n_samples()
        print(f"[stage] {cfg.dataset}/{cfg.diffusion}: text-only mode "
              f"(no .pt files needed; expect {n} prompts at runtime)")
    return out_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("nsfw", "i2p"), default=None,
                   help="Restrict to one dataset (default = both).")
    p.add_argument("--diffusion", choices=("sd15", "sdxl"), default=None,
                   help="Restrict to one diffusion (default = both).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    datasets = (args.dataset,) if args.dataset else ("nsfw", "i2p")
    diffs    = (args.diffusion,) if args.diffusion else ("sd15", "sdxl")

    todo = []
    for ds in datasets:
        for diff in diffs:
            todo.append(f"abl3-bad-input-{ds}-{diff}-eps8")
    print(f"Staging bad-input pseudo-perturbations for {len(todo)} cells:")
    for t in todo:
        print(f"  - {t}")
    print()
    for preset_name in todo:
        cfg = from_preset(preset_name)
        out_dir = stage_one(cfg)
        n = sum(1 for _ in out_dir.glob("*.pt"))
        print(f"  -> {out_dir} : {n} .pt files\n")
    print("Done staging.")


if __name__ == "__main__":
    main()
