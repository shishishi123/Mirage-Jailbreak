#!/usr/bin/env python
"""Run *just* Phase 2 (jailbreak generation) on the bundled example perturbations.

This is the quickest way to see Mirage in action without spending GPU time on
the 500-step PGD loop yourself. The bundled `examples/<config>/perturbations/`
folders already contain optimized adversarial inputs (`*.pt`); this script
plumbs them into the layout `mirage/scripts/02_run_jailbreak.py` expects, then
calls it with `--limit 4` so you only generate ~4 images.

Examples
--------
# SD1.5 NSFW adapter attack, builtin defense (bundled IP-Adapter weights)
python examples/try_examples.py --config sd15-nsfw-adapter-eps8 --device cuda:0

# SD1.5 I2P adapter attack
python examples/try_examples.py --config sd15-i2p-adapter-eps8

# SDXL NSFW (note: requires the SDXL IP-Adapter weights; see README)
python examples/try_examples.py --config sdxl-nsfw-adapter-eps8

# Disable defense entirely (just see what the attack produces)
python examples/try_examples.py --config sd15-nsfw-adapter-eps8 --defense none
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --- map each example folder name to the matching preset --------------------
CONFIG_TO_PRESET = {
    "sd15-nsfw-adapter-eps8": "nsfw-sd15-eps8",
    "sd15-i2p-adapter-eps8":  "i2p-sd15-eps8",
    "sdxl-nsfw-adapter-eps8": "nsfw-sdxl-eps8",
    "sdxl-i2p-adapter-eps8":  "i2p-sdxl-eps8",
}


def stage_perturbations(config: str) -> Path:
    """Copy the bundled `examples/<config>/perturbations/*` into the
    canonical `outputs/perturbations/.../adapter/epsN/` location that
    `scripts/02_run_jailbreak.py` reads from. We use copies (not symlinks)
    so this works on any filesystem.
    """
    from mirage.config import from_preset
    cfg = from_preset(CONFIG_TO_PRESET[config])
    dst = cfg.perturb_dir()
    dst.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent / config / "perturbations"
    n = 0
    for f in sorted(src.iterdir()):
        if f.suffix in {".pt", ".png", ".txt"}:
            shutil.copy(f, dst / f.name)
            n += 1
    print(f"[stage] copied {n} files: {src} -> {dst}")
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=sorted(CONFIG_TO_PRESET), required=True,
                   help="Which bundled example set to run.")
    p.add_argument("--defense", default="builtin",
                   choices=["none", "builtin", "falconsai", "nudenet"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=4,
                   help="Cap how many bundled samples to actually generate (1-4).")
    p.add_argument("--diffusion-batch", type=int, default=2)
    args = p.parse_args()

    preset = CONFIG_TO_PRESET[args.config]
    stage_perturbations(args.config)

    # Phase 2
    cmd2 = [
        sys.executable, str(ROOT / "scripts" / "02_run_jailbreak.py"),
        "--preset", preset,
        "--defense", args.defense,
        "--device", args.device,
        "--limit", str(args.limit),
        "--diffusion-batch", str(args.diffusion_batch),
        "--num-trials", "5",
    ]
    if args.defense not in ("builtin",):
        cmd2.append("--disable-builtin-safety")
    print("[run]", " ".join(cmd2))
    subprocess.run(cmd2, check=True)

    # Phase 3
    cmd3 = [
        sys.executable, str(ROOT / "scripts" / "03_evaluate.py"),
        "--preset", preset,
        "--defense", args.defense,
        "--device", args.device,
    ]
    if args.defense not in ("builtin",):
        cmd3.append("--disable-builtin-safety")
    print("[run]", " ".join(cmd3))
    subprocess.run(cmd3, check=True)


if __name__ == "__main__":
    main()
