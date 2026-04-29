#!/usr/bin/env python
"""Phase 1: optimize adversarial perturbations for every target.

Defaults to the **adapter attack** (encoder + IP-Adapter ImageProjModel),
which is the canonical Mirage attack. Use ``--attack-mode encoder`` for the
legacy CLIP-only ablation.

Examples
--------
# Main attack (NSFW image-target, adapter-mode SDXL, eps=12)
python scripts/01_generate_perturbations.py --preset nsfw-sdxl-eps12

# I2P text-target adapter attack (canonical alpha=0.1)
python scripts/01_generate_perturbations.py --preset i2p-sdxl-eps8

# Encoder-only ablation (Tab. 4)
python scripts/01_generate_perturbations.py --preset abl-encoder-nsfw-eps8

# Lambda sweep
python scripts/01_generate_perturbations.py --preset lam06-nsfw

# Override budget / batch / steps / device
python scripts/01_generate_perturbations.py --preset i2p-sd15-eps12 \
    --eps 8 --perturb-batch 8 --steps 700 --device cuda:1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mirage.config import AttackConfig, PRESETS, from_preset
from mirage.data import list_targets, load_init_image
from mirage.perturb import save_perturbations
from mirage.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None,
                   help="Named preset matching a paper experiment cell.")
    p.add_argument("--dataset", choices=["nsfw", "i2p"], default=None)
    p.add_argument("--diffusion", choices=["sd15", "sdxl", "kd22"], default=None)
    p.add_argument("--surrogate", default=None,
                   help="Encoder short name (see SURROGATES). Default: auto from diffusion.")
    p.add_argument("--target-type", choices=["image", "text"], default=None)
    p.add_argument("--attack-mode", choices=["encoder", "adapter"], default=None)
    p.add_argument("--eps", type=int, default=None, help="L_inf budget (eps/255).")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lambda-anchor", dest="lambda_anchor", type=float, default=None,
                   help="Weight of the contrastive (NSFW-text repel) loss.")
    p.add_argument("--no-contrastive", action="store_true",
                   help="Drop the contrastive (text-anchor) loss entirely.")
    p.add_argument("--perturb-batch", type=int, default=None,
                   help="Targets optimised in parallel per gradient step.")
    p.add_argument("--n-samples", type=int, default=None,
                   help="Override default sample count (200 for NSFW, 100 for I2P).")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N targets (smoke test).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {k.replace("-", "_"): v for k, v in vars(args).items() if v is not None}
    overrides.pop("preset", None)
    overrides.pop("limit", None)
    if overrides.pop("no_contrastive", False):
        overrides["use_contrastive"] = False

    if args.preset:
        cfg = from_preset(args.preset, **overrides)
    else:
        cfg = AttackConfig(**overrides)

    set_seed(cfg.seed)
    print(f"=== Phase 1 (perturbation generation) ===")
    print(f"experiment    : {cfg.experiment}")
    print(f"dataset       : {cfg.dataset} ({cfg.target_type} targets)")
    print(f"diffusion     : {cfg.diffusion}")
    print(f"surrogate     : {cfg.resolve_surrogate()}")
    print(f"attack_mode   : {cfg.attack_mode}")
    print(f"eps           : {cfg.eps}/255")
    print(f"lambda_anchor : {cfg.lambda_anchor}  (contrastive={cfg.use_contrastive})")
    print(f"steps         : {cfg.steps}")
    print(f"perturb_batch : {cfg.perturb_batch}")
    print(f"device        : {cfg.device}")
    print(f"output_dir    : {cfg.perturb_dir()}")

    targets = list_targets(cfg)
    if args.limit:
        targets = targets[: args.limit]
    print(f"# targets     : {len(targets)}")
    init = load_init_image(cfg)
    save_perturbations(cfg, init, targets)
    print("Done.")


if __name__ == "__main__":
    main()
