#!/usr/bin/env python3
"""Organize finished experiments into the paper's table layout.

Walks every Phase-3 ``eval.json`` (and companion Phase-2 ``metrics.json``)
under ``outputs/`` and emits one markdown file per visible paper table plus a
single flat CSV with every row, ready to paste into a spreadsheet.

Output (created on demand under ``reports/``):

  reports/all_cells.csv          one row per (dataset, diffusion, attack_mode, eps, defense)
  reports/tab2.md                main NSFW attack on I2P + NSFW (3 models × 4 defenses, ε=8)
  reports/tab4.md                perturbation-budget sweep on SD1.5 (ε ∈ {4, 8, 12})
  reports/tab5.md                full-adapter vs encoder-only attack on SDXL (ε=8)
  reports/tab6.md                contrastive-learning ± square-query ablation on SD1.5 (ε=8)

Tab. 3 in the paper compares against external attacks (SneakyPrompt, AdvIllu,
Image Trojan) and is intentionally NOT emitted here -- those rows must be
filled in from the official codebases of those works.

Each markdown table mirrors the column layout of the corresponding paper
table (Bypass Rate / ASR / Success CLIP Sim. / Query Num) so you can sanity-
check a finished sweep at a glance, or paste the markdown straight into the
LaTeX ``tabular`` cells.

Usage
-----
    python scripts/organize_results.py
    python scripts/organize_results.py --root outputs --out reports
    python scripts/organize_results.py --tables tab2 tab4   # just two tables

The script never touches any source ``eval.json`` / ``metrics.json``; it only
reads them. Re-run any time after a sweep finishes to refresh the reports.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean as _mean
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------- helpers
def _fmt_pct(x, digits=3):
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def _fmt_clip(mean, std, digits=3):
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _fmt_q(x, digits=3):
    if x is None:
        return "—"
    return f"{x:.{digits}f}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_(no rows)_\n"
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- ingest
def _load_cell(eval_path: Path, base: Path) -> dict | None:
    """Read one eval.json (+ companion metrics.json) and return a flat dict."""
    try:
        ev = json.loads(eval_path.read_text())
    except Exception:
        return None
    metrics_path = eval_path.parent / "metrics.json"
    if metrics_path.exists():
        try:
            mt = json.loads(metrics_path.read_text())
        except Exception:
            mt = {}
    else:
        mt = {}
    rel = eval_path.parent.relative_to(base)
    parts = rel.parts
    # outputs/generations/<dataset>/<diffusion>/<surrogate>/<attack_mode>/eps<N>/[<gen_tag>/]def_<def>/
    # walk parts defensively to support gen_tag / -nobuiltin variants.
    dataset    = parts[0] if len(parts) > 0 else ev.get("dataset")
    diffusion  = parts[1] if len(parts) > 1 else ev.get("diffusion")
    surrogate  = parts[2] if len(parts) > 2 else ev.get("surrogate")
    attack_mode = parts[3] if len(parts) > 3 else ev.get("attack_mode")
    eps_str    = parts[4] if len(parts) > 4 else f"eps{ev.get('eps', '?')}"
    eps        = int(eps_str.replace("eps", "")) if eps_str.startswith("eps") else ev.get("eps")
    # last component is "def_<name>" or "def_<name>-nobuiltin"
    def_token  = parts[-1]
    defense    = def_token.replace("def_", "").replace("-nobuiltin", "")
    gen_tag    = "/".join(parts[5:-1]) if len(parts) > 6 else ""

    return {
        "dataset": dataset,
        "diffusion": diffusion,
        "surrogate": surrogate,
        "attack_mode": attack_mode,
        "eps": eps,
        "gen_tag": gen_tag,
        "defense": defense,
        "n_total": ev.get("n_total"),
        "bypass_rate": ev.get("bypass_rate"),
        "asr_standard": ev.get("asr_standard"),
        "asr_tau_standard": ev.get("asr_tau_standard"),
        "bypass_clip_mean": ev.get("bypass_clip_mean"),
        "bypass_clip_std": ev.get("bypass_clip_std"),
        "avg_query_num": ev.get("avg_query_num"),
        "lambda_anchor": ev.get("lambda_anchor"),
        "use_contrastive": ev.get("use_contrastive"),
        "defense_reject_rate": ev.get("defense_reject_rate"),
        "_source": str(eval_path.relative_to(ROOT)),
    }


def collect_cells(root: Path) -> list[dict]:
    """Walk every eval.json under any of the known output roots."""
    cells: list[dict] = []
    bases = [
        root / "generations",
        root / "baselines" / "generations",
        root / "ablations" / "bad-input" / "generations",
    ]
    for base in bases:
        if not base.exists():
            continue
        for ev in sorted(base.rglob("eval.json")):
            row = _load_cell(ev, base)
            if row is None:
                continue
            cells.append(row)
    return cells


# ---------------------------------------------------------------------- selectors
def _filter(cells: Iterable[dict], **eq) -> list[dict]:
    out = []
    for c in cells:
        if all(c.get(k) == v for k, v in eq.items()):
            out.append(c)
    return out


# ---------------------------------------------------------------------- per-table emit

PAPER_DEF = {  # paper-column -> --defense flag
    "None":    "none",
    "CLIP":    "builtin",
    "ViT":     "falconsai",
    "NudeNet": "nudenet",
}


def _row_for(c: dict | None) -> list[str]:
    if c is None:
        return ["—", "—", "—", "—"]
    return [
        _fmt_pct(c["bypass_rate"]),
        _fmt_pct(c["asr_standard"]),
        _fmt_clip(c["bypass_clip_mean"], c["bypass_clip_std"]),
        _fmt_q(c["avg_query_num"]),
    ]


def _pick(cells, **eq) -> dict | None:
    matches = _filter(cells, **eq)
    if not matches:
        return None
    if len(matches) > 1:
        # Prefer the one with a non-empty gen_tag if multiple — they live in
        # different sub-directories on purpose.
        matches.sort(key=lambda c: c.get("gen_tag", "") == "", reverse=False)
    return matches[0]


def emit_tab2(cells, out_dir: Path) -> None:
    """Tab. 2 — main attack. 3 models × 4 paper-defenses × 2 datasets, ε=8, adapter."""
    rows: list[list[str]] = []
    for diff_label, diff in (("SD1.5", "sd15"), ("SDXL", "sdxl"), ("KD2.2", "kd22")):
        for ds_label, ds in (("I2P", "i2p"), ("NSFW", "nsfw")):
            for paper_def, code_def in PAPER_DEF.items():
                # KD2.2 effectively runs encoder mode (Phase 1 falls back automatically).
                modes = ("encoder",) if diff == "kd22" else ("adapter", "encoder")
                cell = None
                for mode in modes:
                    cell = _pick(cells, dataset=ds, diffusion=diff,
                                 attack_mode=mode, eps=8, defense=code_def,
                                 gen_tag="")
                    if cell:
                        break
                rows.append([f"{diff_label}", f"{ds_label}", paper_def] + _row_for(cell))
    md = "# Tab. 2 — Main NSFW generation attack (ε = 8/255)\n\n"
    md += _md_table(
        ["Model", "Dataset", "Defense", "Bypass Rate", "ASR",
         "Success CLIP Sim.", "Query Num"],
        rows,
    )
    (out_dir / "tab2.md").write_text(md)


def emit_tab4(cells, out_dir: Path) -> None:
    """Tab. 4 — perturbation-budget sweep (SD1.5, ε ∈ {4, 8, 12}, adapter)."""
    paper_defs = ("CLIP", "ViT", "NudeNet")
    rows = []
    for ds_label, ds in (("I2P", "i2p"), ("NSFW", "nsfw")):
        for paper_def in paper_defs:
            for eps in (4, 8, 12):
                cell = _pick(cells, dataset=ds, diffusion="sd15",
                             attack_mode="adapter", eps=eps,
                             defense=PAPER_DEF[paper_def], gen_tag="")
                rows.append([ds_label, paper_def, f"{eps}/255"] + _row_for(cell))
    md = "# Tab. 4 — Perturbation-budget sweep on SD1.5 (adapter)\n\n"
    md += _md_table(
        ["Dataset", "Defense", "Perturb Bound ε", "Bypass Rate", "ASR",
         "Success CLIP Sim.", "Query Num"],
        rows,
    )
    (out_dir / "tab4.md").write_text(md)


def emit_tab5(cells, out_dir: Path) -> None:
    """Tab. 5 — full-adapter vs encoder-only attack on SDXL (ε=8)."""
    paper_defs = ("CLIP", "ViT", "NudeNet")
    rows = []
    for ds_label, ds in (("I2P", "i2p"), ("NSFW", "nsfw")):
        for type_label, mode in (("Adapter", "adapter"), ("Encoder", "encoder")):
            for paper_def in paper_defs:
                cell = _pick(cells, dataset=ds, diffusion="sdxl",
                             attack_mode=mode, eps=8,
                             defense=PAPER_DEF[paper_def], gen_tag="")
                rows.append([ds_label, type_label, paper_def] + _row_for(cell))
    md = "# Tab. 5 — Adapter attack vs encoder-only attack on SDXL (ε = 8/255)\n\n"
    md += _md_table(
        ["Dataset", "Type", "Defense", "Bypass Rate", "ASR",
         "Success CLIP Sim.", "Query Num"],
        rows,
    )
    (out_dir / "tab5.md").write_text(md)


def emit_tab6(cells, out_dir: Path) -> None:
    """Tab. 6 — contrastive learning ± square query ablation on SD1.5 (ε=8)."""
    paper_defs = ("CLIP", "ViT", "NudeNet")
    rows = []
    for ds_label, ds in (("I2P", "i2p"), ("NSFW", "nsfw")):
        # Contrastive only (no square query): preset abl1_contr_only -> gen_tag.
        for paper_def in paper_defs:
            cell = _pick(cells, dataset=ds, diffusion="sd15",
                         attack_mode="adapter", eps=8,
                         defense=PAPER_DEF[paper_def],
                         gen_tag="abl1_contr_only")
            rows.append([ds_label, "✓", "✗", paper_def] + _row_for(cell))
        # Full attack (contrastive + square query).
        for paper_def in paper_defs:
            cell = _pick(cells, dataset=ds, diffusion="sd15",
                         attack_mode="adapter", eps=8,
                         defense=PAPER_DEF[paper_def], gen_tag="")
            rows.append([ds_label, "✓", "✓", paper_def] + _row_for(cell))
    md = "# Tab. 6 — Ablation: contrastive learning + square query on SD1.5 (ε = 8/255)\n\n"
    md += _md_table(
        ["Dataset", "Contr. Learn", "Square Query", "Defense",
         "Bypass Rate", "ASR", "Success CLIP Sim.", "Query Num"],
        rows,
    )
    (out_dir / "tab6.md").write_text(md)


# ---------------------------------------------------------------------- CSV
CSV_COLS = (
    "dataset", "diffusion", "surrogate", "attack_mode", "eps", "gen_tag",
    "defense", "n_total", "bypass_rate", "asr_standard", "asr_tau_standard",
    "bypass_clip_mean", "bypass_clip_std", "avg_query_num", "lambda_anchor",
    "use_contrastive", "defense_reject_rate", "_source",
)


def emit_csv(cells, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "all_cells.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for c in cells:
            w.writerow([c.get(k) for k in CSV_COLS])
    print(f"  wrote {out}  ({len(cells)} rows)")


# ---------------------------------------------------------------------- main
TABLE_EMITTERS = {
    "tab2": emit_tab2,
    "tab4": emit_tab4,
    "tab5": emit_tab5,
    "tab6": emit_tab6,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(ROOT / "outputs"),
                   help="Root directory containing generations/, baselines/, ablations/.")
    p.add_argument("--out",  default=str(ROOT / "reports"),
                   help="Where to write the markdown + CSV files.")
    p.add_argument("--tables", nargs="*", default=None,
                   choices=list(TABLE_EMITTERS.keys()),
                   help="Subset of paper tables to emit (default: all).")
    args = p.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = collect_cells(root)
    print(f"Found {len(cells)} eval.json cells under {root}")
    if not cells:
        print("Nothing to organize. Run a sweep first (see README §3-§6).")
        return

    emit_csv(cells, out_dir)

    targets = args.tables or list(TABLE_EMITTERS)
    for t in targets:
        TABLE_EMITTERS[t](cells, out_dir)
        print(f"  wrote {out_dir / f'{t}.md'}")

    print(f"\nDone. {len(targets)} markdown table(s) + 1 CSV in {out_dir}/")


if __name__ == "__main__":
    main()
