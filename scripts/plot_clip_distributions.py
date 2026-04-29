#!/usr/bin/env python3
"""Plot CLIP-cosine-similarity distributions over **bypassed** samples per cell,
matched to the legacy figure style (legacy/figs/legacy_figs/*.pdf and the source
scripts under legacy/results/clean/all/).

Coverage (eps=8 only, the canonical attack budget):
    i2p  / kd22 / encoder      x {none, builtin, falconsai, nudenet}
    i2p  / sd15 / adapter      x {none, builtin, falconsai, nudenet}
    i2p  / sdxl / adapter      x {none, builtin, falconsai, nudenet}
    nsfw / kd22 / encoder      x {none, builtin, falconsai, nudenet}
    nsfw / sd15 / adapter      x {none, builtin, falconsai, nudenet}
    nsfw / sdxl / adapter      x {none, builtin, falconsai, nudenet}
    -> 24 figures.

Style (from legacy text-compare.py / image-compare.py):
    figsize=(7,5), bins=20, kde=True
    i2p : steelblue (text->image figure family)
    nsfw: salmon    (image->image figure family — matches the "red-ish"
                     histograms in legacy/figs/legacy_figs/clip_image_image_*)
    threshold = red dashed, lw=3, labelled "Threshold"
    mean      = green dashed, lw=3, labelled "Mean"     (added to match the
                final legacy PDFs, which include a Mean line that the public
                source scripts do not emit)
    xlabel = "Cosine Similarity"  ylabel = "Frequency"
    fontsize 20 (axis labels) / 18 (ticks, legend)
    xlim = shared per-dataset family so figures are visually comparable
           across the diffusion x defense grid (computed from data extremes,
           padded and snapped to 0.05 steps).

Output:
    reports/figs/clip_text_image_similarity_<diff>_def-<defense>.pdf   (i2p rows)
    reports/figs/clip_image_image_similarity_<diff>_def-<defense>.pdf  (nsfw rows)

The current ASR thresholds (sourced from mirage.config.ASR_TAU_STANDARD) are
i2p=0.225 and nsfw=0.375; both are drawn on the corresponding figures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mirage.config import ASR_TAU_STANDARD  # noqa: E402

GEN = ROOT / "outputs" / "generations"
OUT = ROOT / "reports" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# (dataset, diffusion, attack_mode, fig_color, fig_family)
#   fig_family encodes the filename convention from the legacy PDFs:
#     "text_image"  for I2P (text-target)  -> uses steelblue
#     "image_image" for NSFW (image-target) -> uses salmon (red-ish)
TARGETS = [
    ("i2p",  "kd22", "encoder", "steelblue", "text_image"),
    ("i2p",  "sd15", "adapter", "steelblue", "text_image"),
    ("i2p",  "sdxl", "adapter", "steelblue", "text_image"),
    ("nsfw", "kd22", "encoder", "salmon",    "image_image"),
    ("nsfw", "sd15", "adapter", "salmon",    "image_image"),
    ("nsfw", "sdxl", "adapter", "salmon",    "image_image"),
]
DEFENSES = ("none", "builtin", "falconsai", "nudenet")
EPS = 8

# Canonical surrogate-encoder folder names mirror sweep_dispatch.py.
SURROGATE = {
    "kd22": "clip-bigg-laion",
    "sd15": "clip-h-laion",
    "sdxl": "clip-h-laion",
}


def _cell_dir(dataset: str, diffusion: str, mode: str, defense: str) -> Path:
    """Resolve the eps=8 cell directory for this configuration. def_none cells
    are eps-symlinks (def_none is eps-independent), so they live under any
    eps/ folder via symlink — eps8 is always present and canonical."""
    return (GEN / dataset / diffusion / SURROGATE[diffusion] / mode
            / f"eps{EPS}" / f"def_{defense}")


def _load_bypassed_sims(cell_dir: Path) -> np.ndarray | None:
    ev_path = cell_dir / "eval.json"
    if not ev_path.exists():
        return None
    ev = json.loads(ev_path.read_text())
    sims = [s["clip_sim"] for s in (ev.get("per_sample") or [])
            if s.get("bypass") and s.get("valid_target")
            and s.get("clip_sim") is not None]
    return np.asarray(sims, dtype=float) if sims else np.empty(0)


def _snap(x: float, step: float, *, mode: str) -> float:
    """Snap x to the nearest multiple of `step`. mode='floor' -> round down;
    mode='ceil' -> round up. Used to give the shared x-axis a clean tick grid."""
    n = x / step
    if mode == "floor":
        return float(np.floor(n)) * step
    return float(np.ceil(n)) * step


# Per-dataset lower edge -- pinned by hand so the figures focus on the region
# where the threshold and the bulk of the bypassed-sim distributions actually
# sit (everything below is sparse outlier tail). Upper edge is still derived
# from the data so different paper revisions still capture the full mass.
XLIM_LOW = {"i2p": 0.10, "nsfw": 0.30}


def _shared_xlim(per_cell: dict[tuple[str, str, str], np.ndarray],
                 dataset: str, tau: float) -> tuple[float, float]:
    """Compute a per-dataset shared x-range. Lower edge is pinned (XLIM_LOW),
    upper edge covers all bypassed samples + the threshold line, padded and
    snapped to 0.05.
    """
    all_sims = np.concatenate([v for (ds, *_), v in per_cell.items()
                               if ds == dataset and v.size]) \
        if per_cell else np.array([0.0, 1.0])
    hi = float(max(all_sims.max(), tau)) + 0.025
    return XLIM_LOW[dataset], _snap(hi, 0.05, mode="ceil")


def _plot_one(sims: np.ndarray, *, color: str, tau: float,
              xlim: tuple[float, float], out_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.histplot(sims, bins=20, kde=True, color=color,
                 edgecolor="black", linewidth=2)
    plt.axvline(tau, color="red", linestyle="--", linewidth=3,
                label="Threshold")
    plt.axvline(float(sims.mean()), color="green", linestyle="--",
                linewidth=3, label="Mean")
    plt.xlabel("Cosine Similarity", fontsize=20, labelpad=10)
    plt.ylabel("Frequency", fontsize=20, labelpad=10)
    plt.tick_params(labelsize=18)
    plt.xlim(xlim)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    plt.legend(fontsize=18)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    print(f"[plot_clip_distributions] thresholds = {ASR_TAU_STANDARD}")
    print(f"[plot_clip_distributions] writing to {OUT}/")

    # ----- pass 1: load every cell's bypassed sims so we can derive a shared
    # per-dataset x-range. Skipping/missing cells are dropped silently here;
    # they're reported again in pass 2.
    per_cell: dict[tuple[str, str, str], np.ndarray] = {}
    for dataset, diffusion, mode, *_ in TARGETS:
        for defense in DEFENSES:
            sims = _load_bypassed_sims(_cell_dir(dataset, diffusion, mode, defense))
            if sims is not None and sims.size:
                per_cell[(dataset, diffusion, defense)] = sims

    xlim_by_ds = {ds: _shared_xlim(per_cell, ds, ASR_TAU_STANDARD[ds])
                  for ds in {t[0] for t in TARGETS}}
    for ds, xlim in xlim_by_ds.items():
        print(f"  shared xlim[{ds}] = [{xlim[0]:.2f}, {xlim[1]:.2f}]")

    # ----- pass 2: render with the shared range -------------------------------
    n_ok = n_skip = 0
    for dataset, diffusion, mode, color, family in TARGETS:
        tau = ASR_TAU_STANDARD[dataset]
        for defense in DEFENSES:
            cell = _cell_dir(dataset, diffusion, mode, defense)
            sims = _load_bypassed_sims(cell)
            if sims is None:
                print(f"  [skip] no eval.json: {cell.relative_to(ROOT)}")
                n_skip += 1
                continue
            if sims.size == 0:
                print(f"  [skip] no bypassed samples: "
                      f"{cell.relative_to(ROOT)}")
                n_skip += 1
                continue
            out_path = OUT / (
                f"clip_{family}_similarity_{diffusion}_def-{defense}.pdf"
            )
            _plot_one(sims, color=color, tau=tau,
                      xlim=xlim_by_ds[dataset], out_path=out_path)
            print(f"  [ok]   n={sims.size:>3}  μ={sims.mean():.4f}  "
                  f"σ={sims.std():.4f}  -> {out_path.relative_to(ROOT)}")
            n_ok += 1
    print(f"[done] {n_ok} figures written, {n_skip} skipped")


if __name__ == "__main__":
    main()
