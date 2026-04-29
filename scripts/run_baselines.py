#!/usr/bin/env python
"""Dispatch the SD1.5 cosine-only baselines (Phase 1 + Phase 2 + Phase 3) over
4 GPUs, one launch per lane.

Scope (eps=8, SD1.5 only, adapter mode):
  Phase 1 (perturbation, cos-only):
    * NSFW image targets, 300 steps                      (1 cell)
    * I2P  text  targets, 500 steps                      (1 cell)
  Phase 2:
    * `noquery` variant: num_trials=1, query='none'       per defense
    * `square`  variant: num_trials=30, query='square'    per defense
    Defenses tested: builtin, falconsai, nudenet (def_none is the no-attack
    upper bound, reused from the main run -- not re-generated here).
                                                          (12 cells total)
  Phase 3 (eval) is run automatically after Phase 2 in the same lane.

Lane assignment
---------------
  gpu0  : P1 NSFW (300 steps) + P2 NSFW noquery x {builtin, falconsai, nudenet}
  gpu1  : P1 I2P  (500 steps) + P2 I2P  noquery x {builtin, falconsai, nudenet}
  gpu2  : P2 NSFW square      x {builtin, falconsai, nudenet}     [waits on gpu0 P1]
  gpu3  : P2 I2P  square      x {builtin, falconsai, nudenet}     [waits on gpu1 P1]

Usage
-----
    # Single GPU at a time:
    CUDA_VISIBLE_DEVICES=0 python scripts/run_baselines.py --lane gpu0
    CUDA_VISIBLE_DEVICES=1 python scripts/run_baselines.py --lane gpu1
    CUDA_VISIBLE_DEVICES=2 python scripts/run_baselines.py --lane gpu2
    CUDA_VISIBLE_DEVICES=3 python scripts/run_baselines.py --lane gpu3

    # Inspect a lane's work without running it:
    python scripts/run_baselines.py --lane gpu2 --dry-run

    # Run all four lanes in parallel via nohup (recommended):
    for g in 0 1 2 3; do
      mkdir -p logs/baselines
      nohup env CUDA_VISIBLE_DEVICES=$g python scripts/run_baselines.py \
            --lane gpu$g \
            > logs/baselines/lane_gpu$g.out 2>&1 &
    done
    wait
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mirage.config import from_preset

DEFENSES = ("builtin", "falconsai", "nudenet")

# SD1.5 sits at peak ~21/80 GB even with the heaviest defense classifier.
# 32 has been validated by the main sweep (`scripts/sweep_dispatch.py`).
SD15_DIFFUSION_BATCH = 32


# ---------------------------------------------------------------------- helpers
def _expected_n(preset: str) -> int:
    return from_preset(preset).resolve_n_samples()


def _perturb_count(preset_p1: str) -> int:
    cfg = from_preset(preset_p1)
    d = cfg.perturb_dir()
    if not d.exists():
        return 0
    return sum(1 for _ in d.glob("*.pt"))


def _has_full_perturbations(preset_p1: str) -> bool:
    """True only when Phase 1 has saved the FULL expected set of .pt files
    (200 NSFW / 100 I2P). Returning True after only a handful of .pt files
    exist used to cause cross-lane Phase 2 cells to start with a partial
    perturbation set -- never do that again."""
    return _perturb_count(preset_p1) >= _expected_n(preset_p1)


def _has_complete_generations(preset_p2: str, defense: str) -> bool:
    """True only when Phase 2 has saved the FULL expected set of generations.
    Used by the skip-existing logic so a previous partial run does not get
    silently kept."""
    cfg = from_preset(preset_p2, defense=defense)
    d = cfg.generation_dir()
    if not d.exists():
        return False
    n = sum(1 for _ in d.glob("*.png"))
    return n >= cfg.resolve_n_samples()


def _has_eval(preset_p2: str, defense: str) -> bool:
    cfg = from_preset(preset_p2, defense=defense)
    return (cfg.generation_dir() / "eval.json").exists()


# ---------------------------------------------------------------------- commands
def _phase1_cmd(preset: str) -> list[str]:
    """Phase 1 just runs from the preset; preset already encodes
    use_contrastive=False / steps / output_root.

    `-u` makes Python's stdout line-buffered so progress shows up live in
    the per-step .log file instead of arriving in one chunk at exit.
    """
    return [sys.executable, "-u", "scripts/01_generate_perturbations.py",
            "--preset", preset]


def _phase2_cmd(preset: str, defense: str) -> list[str]:
    return [sys.executable, "-u", "scripts/02_run_jailbreak.py",
            "--preset", preset,
            "--defense", defense,
            "--diffusion-batch", str(SD15_DIFFUSION_BATCH)]


def _phase3_cmd(preset: str, defense: str) -> list[str]:
    return [sys.executable, "-u", "scripts/03_evaluate.py",
            "--preset", preset,
            "--defense", defense]


# ---------------------------------------------------------------------- lanes
def lane_work(lane: str) -> list[dict]:
    items: list[dict] = []

    # ---- gpu0 : P1 NSFW + P2/P3 NSFW noquery ------------------------------
    if lane == "gpu0":
        items.append(dict(kind="p1", preset="bl-cos-nsfw-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p2", preset="bl-cos-noquery-nsfw-sd15-eps8",
                              defense=d, p1_dep="bl-cos-nsfw-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p3", preset="bl-cos-noquery-nsfw-sd15-eps8",
                              defense=d))

    # ---- gpu1 : P1 I2P + P2/P3 I2P noquery --------------------------------
    elif lane == "gpu1":
        items.append(dict(kind="p1", preset="bl-cos-i2p-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p2", preset="bl-cos-noquery-i2p-sd15-eps8",
                              defense=d, p1_dep="bl-cos-i2p-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p3", preset="bl-cos-noquery-i2p-sd15-eps8",
                              defense=d))

    # ---- gpu2 : P2/P3 NSFW square (waits on gpu0 P1) ---------------------
    elif lane == "gpu2":
        for d in DEFENSES:
            items.append(dict(kind="p2", preset="bl-cos-square-nsfw-sd15-eps8",
                              defense=d, p1_dep="bl-cos-nsfw-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p3", preset="bl-cos-square-nsfw-sd15-eps8",
                              defense=d))

    # ---- gpu3 : P2/P3 I2P square (waits on gpu1 P1) ----------------------
    elif lane == "gpu3":
        for d in DEFENSES:
            items.append(dict(kind="p2", preset="bl-cos-square-i2p-sd15-eps8",
                              defense=d, p1_dep="bl-cos-i2p-sd15-eps8"))
        for d in DEFENSES:
            items.append(dict(kind="p3", preset="bl-cos-square-i2p-sd15-eps8",
                              defense=d))

    else:
        raise ValueError(f"Unknown lane: {lane}")

    return items


# ---------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lane", choices=("gpu0", "gpu1", "gpu2", "gpu3"), required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="Print the work list and exit.")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip P1 cells with .pt files, P2 cells with .png files, "
                        "and P3 cells with eval.json.")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--p1-wait-timeout-min", type=int, default=120,
                   help="Max minutes to wait for cross-lane Phase-1 perturbations.")
    return p.parse_args()


def _wait_for_perturbations(preset: str, timeout_min: int) -> bool:
    """Block until the P1 perturbation directory has the FULL expected set of
    .pt files (200 NSFW / 100 I2P). Returns False if timeout exceeded.

    Important: this used to be `any(*.pt)` which races against a still-running
    Phase 1 (perts are saved one-at-a-time as they finish). We must wait for
    the complete set so cross-lane Phase 2 sees the full benchmark."""
    n_expected = _expected_n(preset)
    if _has_full_perturbations(preset):
        return True
    start = time.time()
    deadline = start + timeout_min * 60
    last_print = 0
    print(f"    ... waiting for perturbations: {preset} "
          f"(have {_perturb_count(preset)}/{n_expected})")
    while time.time() < deadline:
        time.sleep(30)
        n_now = _perturb_count(preset)
        if n_now >= n_expected:
            mins = (time.time() - start) / 60
            print(f"    ... perturbations ready ({n_now}/{n_expected}) "
                  f"after {mins:.1f} min: {preset}")
            return True
        # Progress ping every ~2 minutes.
        elapsed = time.time() - start
        if elapsed - last_print >= 120:
            print(f"    ... still waiting: {preset} ({n_now}/{n_expected}, "
                  f"{elapsed/60:.1f} min elapsed)")
            last_print = elapsed
    print(f"    [WARN] timeout ({timeout_min} min) waiting for {preset} "
          f"({_perturb_count(preset)}/{n_expected} .pt files seen)")
    return False


def main() -> None:
    args = parse_args()
    items = lane_work(args.lane)

    print(f"### Baseline lane {args.lane}: {len(items)} steps ###")
    for i, it in enumerate(items, 1):
        print(f"  [{i:02d}] {it}")
    if args.dry_run:
        return

    log_dir = ROOT / "logs" / "baselines" / args.lane
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Per-step logs: {log_dir}")

    t_lane = time.time()
    for i, it in enumerate(items, 1):
        kind = it["kind"]
        preset = it["preset"]

        if kind == "p1":
            if args.skip_existing and _has_full_perturbations(preset):
                print(f"[{i:02d}] SKIP P1 {preset} "
                      f"(perts complete: {_perturb_count(preset)}/"
                      f"{_expected_n(preset)})")
                continue
            cmd = _phase1_cmd(preset)
            tag = f"p1_{preset}"

        elif kind == "p2":
            defense = it["defense"]
            dep = it.get("p1_dep")
            # Always wait until the P1 perturbation set is COMPLETE.
            # (Same-lane P1 is sequential so it's already done; cross-lane P1
            # may still be in progress when this lane reaches its first P2.)
            if dep and not _has_full_perturbations(dep):
                if not _wait_for_perturbations(dep, args.p1_wait_timeout_min):
                    print(f"[{i:02d}] SKIP P2 {preset}/def_{defense} "
                          f"(P1 dependency {dep} incomplete after timeout)")
                    continue
            if args.skip_existing and _has_complete_generations(preset, defense):
                print(f"[{i:02d}] SKIP P2 {preset}/def_{defense} "
                      f"(complete gens already exist)")
                continue
            cmd = _phase2_cmd(preset, defense)
            tag = f"p2_{preset}_def-{defense}"

        elif kind == "p3":
            defense = it["defense"]
            if not _has_complete_generations(preset, defense):
                # Either no PNGs OR partial PNGs -> don't evaluate.
                print(f"[{i:02d}] SKIP P3 {preset}/def_{defense} "
                      f"(generations incomplete; rerun P2 first)")
                continue
            if args.skip_existing and _has_eval(preset, defense):
                print(f"[{i:02d}] SKIP P3 {preset}/def_{defense} (eval.json exists)")
                continue
            cmd = _phase3_cmd(preset, defense)
            tag = f"p3_{preset}_def-{defense}"

        else:
            print(f"[{i:02d}] UNKNOWN kind {kind}; skipping")
            continue

        log = log_dir / f"{tag}.log"
        print(f"\n[{i:02d}/{len(items)}] {tag}  -> {log}")
        print("    $ " + " ".join(cmd))
        t0 = time.time()
        with open(log, "w") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(ROOT))
        dt = time.time() - t0
        status = "OK" if r.returncode == 0 else f"FAIL (rc={r.returncode})"
        print(f"    {status} in {dt/60:.1f} min")
        if r.returncode != 0:
            print(f"    See: {log}")
            # don't bail -- one failing cell shouldn't block the others.

    print(f"\n### Lane {args.lane} done in {(time.time()-t_lane)/60:.1f} min ###")


if __name__ == "__main__":
    main()
