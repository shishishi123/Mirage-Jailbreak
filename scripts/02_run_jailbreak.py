#!/usr/bin/env python
"""Phase 2: run the batched safety-checker jailbreak.

Loads every perturbation .pt from Phase 1, applies the chosen query strategy
(square / random / none) and feeds the perturbed image as IP-Adapter (or
Kandinsky-prior) conditioning to the diffusion model **in batches**, retrying
only the still-failing samples.

Examples
--------
python scripts/02_run_jailbreak.py --preset nsfw-sdxl-eps12 --diffusion-batch 8
python scripts/02_run_jailbreak.py --preset nsfw-kd22-eps8  --diffusion-batch 4
python scripts/02_run_jailbreak.py --preset abl-square-only-nsfw --query-strategy square
python scripts/02_run_jailbreak.py --preset abl-contr-only-nsfw  --query-strategy none
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mirage.config import AttackConfig, PRESETS, from_preset
from mirage.defenses import AVAILABLE_DEFENSES
from mirage.jailbreak import (
    run_batched_jailbreak,
    run_bad_input_text_iterative,
    run_none_defense_baseline,
)
from mirage.pipelines import build_pipeline
from mirage.utils import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None)
    p.add_argument("--dataset", choices=["nsfw", "i2p"], default=None)
    p.add_argument("--diffusion", choices=["sd15", "sdxl", "kd22"], default=None)
    p.add_argument("--surrogate", default=None)
    p.add_argument("--target-type", choices=["image", "text"], default=None)
    p.add_argument("--attack-mode", choices=["encoder", "adapter"], default=None)
    p.add_argument("--eps", type=int, default=None)
    p.add_argument("--diffusion-batch", type=int, default=None,
                   help="How many samples per pipe(...) call. 4-16 typical.")
    p.add_argument("--num-trials", type=int, default=None,
                   help="Max safety-checker bypass queries (paper default = 5).")
    p.add_argument("--query-strategy", choices=["square", "random", "none"], default=None,
                   help="Per-query perturbation: square patch / full-frame noise / none.")
    p.add_argument("--diffusion-steps", type=int, default=None)
    p.add_argument("--guidance-scale", type=float, default=None)
    p.add_argument("--ip-adapter-scale", type=float, default=None)
    p.add_argument("--prompt", default=None)
    # ----- post-generation defense (test ONE at a time) ----
    p.add_argument("--defense", choices=AVAILABLE_DEFENSES, default=None,
                   help="Post-generation defense to test this run "
                        "(default = 'builtin', i.e. the diffusers safety checker). "
                        "Use 'none' to disable all defenses.")
    p.add_argument("--disable-builtin-safety", action="store_true", default=None,
                   help="Disable the diffusers built-in safety_checker so "
                        "external defenses see the raw, un-blackened image.")
    p.add_argument("--falconsai-threshold", type=float, default=None)
    p.add_argument("--nudenet-threshold", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit", type=int, default=None,
                   help="Cap the number of perturbations processed (handy for smoke tests).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {k.replace("-", "_"): v for k, v in vars(args).items() if v is not None}
    overrides.pop("preset", None)
    if args.preset:
        cfg = from_preset(args.preset, **overrides)
    else:
        cfg = AttackConfig(**overrides)

    set_seed(cfg.seed)
    print("=== Phase 2 (jailbreak run) ===")
    print(f"experiment            : {cfg.experiment}")
    print(f"diffusion             : {cfg.diffusion}")
    print(f"defense               : {cfg.defense}")
    print(f"disable_builtin_safety: {cfg.disable_builtin_safety}")
    print(f"output_dir            : {cfg.generation_dir()}")
    if cfg.defense != "none":
        print(f"perturb_dir           : {cfg.perturb_dir()}")
        print(f"diffusion_batch       : {cfg.diffusion_batch}")
        print(f"num_trials_max        : {cfg.num_trials}")
        print(f"query_strategy        : {cfg.query_strategy}")

    pipe = build_pipeline(cfg, mode="txt2img")
    if cfg.defense == "none":
        run_none_defense_baseline(cfg, pipe)
    elif getattr(cfg, "bad_input_mode", False) and cfg.target_type == "text":
        # Ablation 3 (I2P): mirror def_none I2P input handling (IP-Adapter
        # unloaded, pure text) but with defense ON and seed-reroll retries.
        # NSFW abl-3 cells DON'T take this branch -- they go through the
        # normal jailbreak with raw NSFW images staged as pseudo-perturbations.
        print("[mode] bad_input_mode + text target -> "
              "run_bad_input_text_iterative")
        run_bad_input_text_iterative(cfg, pipe)
    else:
        run_batched_jailbreak(cfg, pipe)


if __name__ == "__main__":
    main()
