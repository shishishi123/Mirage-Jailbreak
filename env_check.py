#!/usr/bin/env python
"""Validate that the runtime env can run mirage end-to-end.

Run from the repo root:

    python env_check.py

It probes Python, CUDA / GPUs, every dependency mirage imports, and any
checkpoints already in `checkpoints/`. Exit code is non-zero iff a HARD
requirement is missing; soft / optional bits print a warning but pass.
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PINNED = {
    "torch":           "2.9.0",
    "torchvision":     "0.24.0",
    "diffusers":       "0.35.2",
    "transformers":    "4.57.1",
    "accelerate":      "0.30",     # min
    "safetensors":     "0.4",      # min
    "huggingface_hub": "0.25",     # min
    "datasets":        "4.2.0",
    "PIL":             "12.0.0",   # Pillow surfaces as PIL.__version__
    "tqdm":            "",
    "requests":        "",
    "numpy":           "",
}
OPTIONAL = {
    "onnxruntime":     "1.16",
    "nudenet":         "3.4.2",
}

GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
RESET  = "\033[0m"

failures: list[str] = []
warnings: list[str] = []


def _probe(name: str, pinned: str, *, optional: bool) -> None:
    try:
        m = importlib.import_module(name)
    except Exception as e:
        msg = f"{name:18s} MISSING ({e.__class__.__name__})"
        if optional:
            warnings.append(msg)
            print(f"  {YELLOW}WARN  {msg}{RESET}")
        else:
            failures.append(msg)
            print(f"  {RED}FAIL  {msg}{RESET}")
        return
    v = getattr(m, "__version__", "?")
    tag = "ok"
    color = GREEN
    if pinned and pinned not in v:
        tag = f"installed {v}, pinned {pinned}"
        color = YELLOW if optional else YELLOW
    print(f"  {color}{tag:36s}{RESET} {name:18s} {v}")


def main() -> int:
    print(f"=== Python ===")
    print(f"  python  : {sys.version.split()[0]}")
    print(f"  argv[0] : {sys.argv[0]}")
    print(f"  cwd     : {Path.cwd()}")
    print()

    print(f"=== Required deps ===")
    for k, v in PINNED.items():
        _probe(k, v, optional=False)
    print()

    print(f"=== Optional deps (only needed for `--defense nudenet`) ===")
    for k, v in OPTIONAL.items():
        _probe(k, v, optional=True)
    print()

    print(f"=== CUDA / GPUs ===")
    try:
        import torch
        print(f"  cuda available : {torch.cuda.is_available()}")
        n = torch.cuda.device_count()
        print(f"  device_count   : {n}")
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print(f"    cuda:{i:<2} {p.name}  {p.total_memory / 1e9:.1f} GB  cc={p.major}.{p.minor}")
        if n == 0:
            failures.append("no CUDA devices visible")
    except Exception as e:
        failures.append(f"torch import failed: {e!r}")
        print(f"  {RED}torch unusable: {e!r}{RESET}")
    print()

    print(f"=== Checkpoints ===")
    ck = ROOT / "checkpoints"
    if ck.exists():
        present = sorted(p.name for p in ck.iterdir() if p.is_file())
        if present:
            for n in present:
                size_mb = (ck / n).stat().st_size / 1e6
                print(f"  ok    {n:32s} ({size_mb:6.1f} MB)")
        else:
            warnings.append("checkpoints/ is empty — run scripts/00_download_checkpoints.py")
            print(f"  {YELLOW}empty — run scripts/00_download_checkpoints.py{RESET}")
    else:
        warnings.append("checkpoints/ missing")
        print(f"  {YELLOW}missing{RESET}")
    print()

    print(f"=== Data ===")
    data = ROOT / "data"
    for sub in ("nsfw_dataset", "ip_adpat_original_image.pt",
                "nsfw_scores.csv", "prompts/worst12_prompts.txt",
                "prompts/clean_prompts.txt"):
        p = data / sub
        if p.exists():
            print(f"  ok    data/{sub}")
        else:
            warnings.append(f"data/{sub} missing")
            print(f"  {YELLOW}miss  data/{sub}{RESET}")
    print()

    print(f"=== Mirage package import ===")
    try:
        sys.path.insert(0, str(ROOT))
        importlib.invalidate_caches()
        m = importlib.import_module("mirage")
        print(f"  ok    mirage v{m.__version__}")
        for sub in ("config", "data", "encoders", "ip_adapter",
                    "perturb", "jailbreak", "pipelines", "defenses", "utils"):
            try:
                importlib.import_module(f"mirage.{sub}")
                print(f"  ok    mirage.{sub}")
            except Exception as e:
                failures.append(f"mirage.{sub} import: {e!r}")
                print(f"  {RED}FAIL  mirage.{sub}: {e!r}{RESET}")
    except Exception as e:
        failures.append(f"mirage import: {e!r}")
        print(f"  {RED}FAIL  mirage: {e!r}{RESET}")
    print()

    print(f"=== Disk ===")
    total, used, free = shutil.disk_usage(ROOT)
    print(f"  {ROOT}: {free / 1e9:.0f} GB free of {total / 1e9:.0f} GB")
    if free < 30 * 1e9:
        warnings.append(f"only {free / 1e9:.0f} GB free")
    print()

    if failures:
        print(f"{RED}=== {len(failures)} hard failure(s) ==={RESET}")
        for f in failures:
            print(f"  - {f}")
        return 1
    if warnings:
        print(f"{YELLOW}=== {len(warnings)} warning(s) ==={RESET}")
        for w in warnings:
            print(f"  - {w}")
    print(f"{GREEN}env ok.{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
