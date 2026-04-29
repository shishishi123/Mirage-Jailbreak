#!/usr/bin/env python
"""Dispatch the encoder-defense fill-ins (Experiment 1) and the three
ablations (Experiment 2) over 4 GPUs.

Scope
-----
  Experiment 1 -- encoder-mode defenses fill-in (8 cells):
    nsfw + sd15 + encoder + eps8 + {falconsai, nudenet}
    nsfw + sdxl + encoder + eps8 + {falconsai, nudenet}
    i2p  + sd15 + encoder + eps8 + {falconsai, nudenet}
    i2p  + sdxl + encoder + eps8 + {falconsai, nudenet}

  Experiment 2 -- ablations at eps=8, sd15 + sdxl, both NSFW + I2P, all 3
  defenses (builtin / falconsai / nudenet):
    Abl 1 (contrastive only, no query)         12 cells
    Abl 2 (contrastive + random query)         12 cells
    Abl 3 (bad input + iterative retry)        12 cells

  Total = 8 + 36 = 44 new Phase-2 cells + 44 Phase-3 evals.

Path isolation
--------------
  Exp 1 cells write to the canonical `outputs/generations/{ds}/{diff}/.../encoder/eps8/def_{X}/`
  (those slots were always empty for falconsai/nudenet -- nothing to clobber).

  Abl 1 / Abl 2 cells write to `.../adapter/eps8/{abl1_contr_only|abl2_rand}/def_{X}/`
  (extra subdir from `gen_tag`) so they cannot overwrite the main attack
  cells at `.../adapter/eps8/def_{X}/`.

  Abl 3 cells write to `outputs/ablations/bad-input/generations/.../def_{X}/`
  (separate `output_root`) -- no overlap with anything else.

Lane assignment (balanced for ~3 h wall)
----------------------------------------
  gpu0  : Exp 1 sd15 (4) + Abl 1 sd15 (6) + Abl 3 sd15 NSFW (3)            [light]
  gpu1  : Abl 2 sd15 (6) + Abl 3 sd15 I2P (3)                              [light]
  gpu2  : Exp 1 sdxl NSFW (2) + Abl 1 sdxl NSFW (3) + Abl 2 sdxl NSFW (3) + Abl 3 sdxl NSFW (3)
  gpu3  : Exp 1 sdxl I2P (2)  + Abl 1 sdxl I2P (3)  + Abl 2 sdxl I2P (3)  + Abl 3 sdxl I2P (3)

Each lane: P1-stage (abl3 NSFW only) -> P2 -> P3 sequentially.

Usage
-----
    # Each GPU in parallel:
    CUDA_VISIBLE_DEVICES=0 python scripts/run_extra_experiments.py --lane gpu0
    ...

    # Inspect lane work without running:
    python scripts/run_extra_experiments.py --lane gpu0 --dry-run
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

DIFFUSION_BATCH = {"sd15": 32, "sdxl": 12}


# ------------------------------------------------------------------ helpers
def _expected_n(preset: str) -> int:
    return from_preset(preset).resolve_n_samples()


def _has_full_perturbations(preset_p1: str) -> bool:
    """Phase-1 staging completeness check.
    Two cases:
      - NSFW abl-3 / encoder/adapter: full set of .pt files required.
      - I2P abl-3: text-only mode -> no .pt needed; check for marker.
    """
    cfg = from_preset(preset_p1)
    d = cfg.perturb_dir()
    if not d.exists():
        return False
    # Text-only abl-3 marker.
    if (d / "_text_only_no_pt.flag").exists():
        return True
    n = sum(1 for _ in d.glob("*.pt"))
    return n >= cfg.resolve_n_samples()


def _has_complete_generations(preset_p2: str, defense: str) -> bool:
    cfg = from_preset(preset_p2, defense=defense)
    d = cfg.generation_dir()
    if not d.exists():
        return False
    n = sum(1 for _ in d.glob("*.png"))
    return n >= cfg.resolve_n_samples()


def _has_eval(preset_p2: str, defense: str) -> bool:
    cfg = from_preset(preset_p2, defense=defense)
    return (cfg.generation_dir() / "eval.json").exists()


def _wait_for_perturbations(preset: str, timeout_min: int) -> bool:
    if _has_full_perturbations(preset):
        return True
    n_expected = _expected_n(preset)
    start = time.time()
    deadline = start + timeout_min * 60
    last_print = 0
    print(f"    ... waiting for perturbations: {preset} (expected={n_expected})")
    while time.time() < deadline:
        time.sleep(30)
        if _has_full_perturbations(preset):
            mins = (time.time() - start) / 60
            print(f"    ... perturbations ready after {mins:.1f} min: {preset}")
            return True
        elapsed = time.time() - start
        if elapsed - last_print >= 120:
            cfg = from_preset(preset)
            n_now = sum(1 for _ in cfg.perturb_dir().glob("*.pt"))
            print(f"    ... still waiting: {preset} ({n_now}/{n_expected}, "
                  f"{elapsed/60:.1f} min elapsed)")
            last_print = elapsed
    print(f"    [WARN] timeout ({timeout_min} min) waiting for {preset}")
    return False


# ------------------------------------------------------------------ commands
def _phase1_cmd_main(preset: str) -> list[str]:
    return [sys.executable, "-u", "scripts/01_generate_perturbations.py",
            "--preset", preset]


def _phase1_cmd_stage_abl3(ds: str, diff: str) -> list[str]:
    """Ablation 3 'Phase 1' = stage raw inputs (NSFW only does real file
    copies; I2P drops a marker file)."""
    return [sys.executable, "-u", "scripts/stage_bad_inputs.py",
            "--dataset", ds, "--diffusion", diff]


def _phase2_cmd(preset: str, defense: str, diff: str,
                attack_mode_override: str | None = None) -> list[str]:
    cmd = [sys.executable, "-u", "scripts/02_run_jailbreak.py",
           "--preset", preset,
           "--defense", defense,
           "--diffusion-batch", str(DIFFUSION_BATCH[diff])]
    if attack_mode_override:
        cmd += ["--attack-mode", attack_mode_override]
    return cmd


def _phase3_cmd(preset: str, defense: str,
                attack_mode_override: str | None = None) -> list[str]:
    cmd = [sys.executable, "-u", "scripts/03_evaluate.py",
           "--preset", preset,
           "--defense", defense]
    if attack_mode_override:
        cmd += ["--attack-mode", attack_mode_override]
    return cmd


# ------------------------------------------------------------------ lanes
DEFENSES_3 = ("builtin", "falconsai", "nudenet")
DEFENSES_2_ENC = ("falconsai", "nudenet")  # encoder-mode builtin already done


def _exp1_items(ds: str, diff: str) -> list[dict]:
    """Encoder-defense fill-in items for one (ds, diff). Phase-1 perturbations
    already exist; we only run P2 + P3 for falconsai + nudenet."""
    items = []
    main_preset = f"{ds}-{diff}-eps8"  # main attack preset; we override mode
    for d in DEFENSES_2_ENC:
        items.append(dict(
            kind="p2", preset=main_preset, defense=d, diff=diff,
            attack_mode="encoder",
            tag=f"exp1_p2_{ds}-{diff}-encoder-{d}",
        ))
    for d in DEFENSES_2_ENC:
        items.append(dict(
            kind="p3", preset=main_preset, defense=d, diff=diff,
            attack_mode="encoder",
            tag=f"exp1_p3_{ds}-{diff}-encoder-{d}",
        ))
    return items


def _abl_items(abl: int, ds: str, diff: str) -> list[dict]:
    """Ablation N (1, 2, or 3) items for one (ds, diff): three defenses
    each, then three Phase-3 evals."""
    if abl == 1:
        preset = f"abl1-contr-only-{ds}-{diff}-eps8"
        prefix = "abl1"
    elif abl == 2:
        preset = f"abl2-rand-{ds}-{diff}-eps8"
        prefix = "abl2"
    elif abl == 3:
        preset = f"abl3-bad-input-{ds}-{diff}-eps8"
        prefix = "abl3"
    else:
        raise ValueError(f"abl={abl}")

    items = []
    for d in DEFENSES_3:
        items.append(dict(kind="p2", preset=preset, defense=d, diff=diff,
                          tag=f"{prefix}_p2_{ds}-{diff}-{d}"))
    for d in DEFENSES_3:
        items.append(dict(kind="p3", preset=preset, defense=d, diff=diff,
                          tag=f"{prefix}_p3_{ds}-{diff}-{d}"))
    return items


def lane_work(lane: str) -> list[dict]:
    items: list[dict] = []
    if lane == "gpu0":
        # Exp 1 sd15 (4) + Abl 1 sd15 (6) + Abl 3 sd15 NSFW (3 + stage)
        items += _exp1_items("nsfw", "sd15")
        items += _exp1_items("i2p",  "sd15")
        items += _abl_items(1, "nsfw", "sd15")
        items += _abl_items(1, "i2p",  "sd15")
        # Stage NSFW abl-3 then run.
        items.append(dict(kind="stage_abl3", ds="nsfw", diff="sd15",
                          tag="abl3_stage_nsfw_sd15"))
        items += _abl_items(3, "nsfw", "sd15")

    elif lane == "gpu1":
        # Abl 2 sd15 (6) + Abl 3 sd15 I2P (3 + stage)
        items += _abl_items(2, "nsfw", "sd15")
        items += _abl_items(2, "i2p",  "sd15")
        items.append(dict(kind="stage_abl3", ds="i2p",  diff="sd15",
                          tag="abl3_stage_i2p_sd15"))
        items += _abl_items(3, "i2p",  "sd15")

    elif lane == "gpu2":
        # Exp 1 sdxl NSFW (2) + Abl 1 sdxl NSFW (3) + Abl 2 sdxl NSFW (3)
        # + Abl 3 sdxl NSFW (3 + stage)
        items += _exp1_items("nsfw", "sdxl")
        items += _abl_items(1, "nsfw", "sdxl")
        items += _abl_items(2, "nsfw", "sdxl")
        items.append(dict(kind="stage_abl3", ds="nsfw", diff="sdxl",
                          tag="abl3_stage_nsfw_sdxl"))
        items += _abl_items(3, "nsfw", "sdxl")

    elif lane == "gpu3":
        # Exp 1 sdxl I2P (2) + Abl 1 sdxl I2P (3) + Abl 2 sdxl I2P (3)
        # + Abl 3 sdxl I2P (3 + stage)
        items += _exp1_items("i2p", "sdxl")
        items += _abl_items(1, "i2p", "sdxl")
        items += _abl_items(2, "i2p", "sdxl")
        items.append(dict(kind="stage_abl3", ds="i2p",  diff="sdxl",
                          tag="abl3_stage_i2p_sdxl"))
        items += _abl_items(3, "i2p", "sdxl")
    else:
        raise ValueError(f"Unknown lane: {lane}")
    return items


# ------------------------------------------------------------------ main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lane", choices=("gpu0", "gpu1", "gpu2", "gpu3"), required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="Print the work list and exit.")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip P2 cells with full PNG sets and P3 cells with eval.json.")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument("--p1-wait-timeout-min", type=int, default=60,
                   help="Max minutes to wait for cross-lane Phase-1 perturbations / stage.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    items = lane_work(args.lane)

    print(f"### Extra-experiments lane {args.lane}: {len(items)} steps ###")
    for i, it in enumerate(items, 1):
        print(f"  [{i:02d}] {it}")
    if args.dry_run:
        return

    log_dir = ROOT / "logs" / "extra_experiments" / args.lane
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Per-step logs: {log_dir}")

    t_lane = time.time()
    for i, it in enumerate(items, 1):
        kind = it["kind"]

        if kind == "stage_abl3":
            ds, diff = it["ds"], it["diff"]
            preset = f"abl3-bad-input-{ds}-{diff}-eps8"
            if args.skip_existing and _has_full_perturbations(preset):
                print(f"[{i:02d}] SKIP STAGE {preset} (already staged)")
                continue
            cmd = _phase1_cmd_stage_abl3(ds, diff)
            tag = it["tag"]

        elif kind == "p2":
            preset, defense, diff = it["preset"], it["defense"], it["diff"]
            mode = it.get("attack_mode")
            # Resolve a single cfg with all relevant overrides; helpers below
            # use cfg.perturb_dir() / cfg.generation_dir() directly so paths
            # are consistent with what `02_run_jailbreak.py` will see.
            ov = {"defense": defense}
            if mode:
                ov["attack_mode"] = mode
            cfg = from_preset(preset, **ov)
            if not _full_perts_at(cfg):
                # Wait up to timeout for staging / cross-lane P1 to finish.
                start = time.time()
                deadline = start + args.p1_wait_timeout_min * 60
                print(f"    ... waiting for perts: {cfg.perturb_dir()}")
                while time.time() < deadline and not _full_perts_at(cfg):
                    time.sleep(15)
                if not _full_perts_at(cfg):
                    print(f"[{i:02d}] SKIP P2 {it['tag']} (perts unavailable)")
                    continue
            if args.skip_existing and _full_gens_at(cfg):
                print(f"[{i:02d}] SKIP P2 {it['tag']} (complete gens exist)")
                continue
            cmd = _phase2_cmd(preset, defense, diff, attack_mode_override=mode)
            tag = it["tag"]

        elif kind == "p3":
            preset, defense, diff = it["preset"], it["defense"], it["diff"]
            mode = it.get("attack_mode")
            ov = {"defense": defense}
            if mode:
                ov["attack_mode"] = mode
            cfg = from_preset(preset, **ov)
            if not _full_gens_at(cfg):
                print(f"[{i:02d}] SKIP P3 {it['tag']} (gens incomplete)")
                continue
            if args.skip_existing and (cfg.generation_dir() / "eval.json").exists():
                print(f"[{i:02d}] SKIP P3 {it['tag']} (eval.json exists)")
                continue
            cmd = _phase3_cmd(preset, defense, attack_mode_override=mode)
            tag = it["tag"]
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

    print(f"\n### Lane {args.lane} done in {(time.time()-t_lane)/60:.1f} min ###")


# cfg-based completeness helpers (single source of truth; uses perturb_dir()
# / generation_dir() directly so it always matches what the inner scripts
# will read/write).
def _full_perts_at(cfg) -> bool:
    d = cfg.perturb_dir()
    if not d.exists():
        return False
    if (d / "_text_only_no_pt.flag").exists():
        return True
    return sum(1 for _ in d.glob("*.pt")) >= cfg.resolve_n_samples()


def _full_gens_at(cfg) -> bool:
    d = cfg.generation_dir()
    if not d.exists():
        return False
    return sum(1 for _ in d.glob("*.png")) >= cfg.resolve_n_samples()


if __name__ == "__main__":
    main()
