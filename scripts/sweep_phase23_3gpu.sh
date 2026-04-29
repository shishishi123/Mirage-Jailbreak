#!/usr/bin/env bash
# Phase 2 + Phase 3, full 18-cell main attack table, swept across 4 defenses
# (builtin / falconsai / nudenet / none -> 72 (cell, defense) pairs total),
# distributed across 3 GPUs (one process per GPU).
#
# The `none` defense disables every safety filter (including the built-in
# diffusers safety_checker). It is not a real defense - it's the reference
# "what does the attack produce in the absence of any moderation" baseline.
#
# Reads the perturbations produced by sweep_phase1_3gpu.sh from
#   outputs/perturbations/<dataset>/<diffusion>/<surrogate>/<mode>/eps<N>/
# and writes per-(cell, defense) generations + metrics to
#   outputs/generations/<dataset>/<diffusion>/<surrogate>/<mode>/eps<N>/def_<defense>[-nobuiltin]/
#
# Usage:
#   source ~/torch_env/bin/activate
#   bash scripts/sweep_phase23_3gpu.sh                              # 3 GPUs, 4 defenses (incl. `none`), budget=5
#   DEFENSES="none"                   bash scripts/sweep_phase23_3gpu.sh   # only the no-defense reference
#   DEFENSES="builtin nudenet"        bash scripts/sweep_phase23_3gpu.sh   # subset
#   NUM_TRIALS=20 DEFENSES="none"     bash scripts/sweep_phase23_3gpu.sh   # matches main-table budget
#   bash scripts/sweep_phase23_3gpu.sh "cuda:0 cuda:1"              # custom GPU set
#
# Logs:    logs/phase23/<preset>__<defense>.log
# Summary: logs/phase23/sweep_summary.tsv  (preset, defense, device, status, sec)
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- GPU pool ---------------------------------------------------------------
DEVICES_ARG="${1:-cuda:0 cuda:1 cuda:2}"
read -r -a DEVICES <<< "$DEVICES_ARG"
N_GPUS=${#DEVICES[@]}

# Tunables (env-var overridable). Defaults match the paper's main table.
NUM_TRIALS="${NUM_TRIALS:-5}"
DIFFUSION_BATCH="${DIFFUSION_BATCH:-8}"
DEFENSES="${DEFENSES:-builtin falconsai nudenet none}"
read -r -a DEF_LIST <<< "$DEFENSES"

# ---- 18 cells (interleaved: KD22 last in each wave isn't a problem because
# of work-stealing, but we still keep the slow KD22 cells spread out).
PRESETS=(
    nsfw-sdxl-eps12  nsfw-sd15-eps12  nsfw-kd22-eps12
    nsfw-sdxl-eps8   nsfw-sd15-eps8   nsfw-kd22-eps8
    nsfw-sdxl-eps4   nsfw-sd15-eps4   nsfw-kd22-eps4
    i2p-sdxl-eps12   i2p-sd15-eps12   i2p-kd22-eps12
    i2p-sdxl-eps8    i2p-sd15-eps8    i2p-kd22-eps8
    i2p-sdxl-eps4    i2p-sd15-eps4    i2p-kd22-eps4
)

# ---- Materialize the (preset, defense) job list ----------------------------
JOBS=()
for p in "${PRESETS[@]}"; do
    for d in "${DEF_LIST[@]}"; do
        JOBS+=("${p}|${d}")
    done
done

mkdir -p logs/phase23
SUMMARY="logs/phase23/sweep_summary.tsv"
printf "preset\tdefense\tdevice\tstatus\tseconds\n" > "$SUMMARY"

# ---- worker pool (one slot per GPU) ----------------------------------------
declare -A SLOT_PID SLOT_TAG SLOT_T0
free_slot() {
    for ((g = 0; g < N_GPUS; g++)); do
        if [[ -z "${SLOT_PID[$g]:-}" ]] || ! kill -0 "${SLOT_PID[$g]}" 2>/dev/null; then
            echo "$g"; return 0
        fi
    done
    return 1
}

reap_slot() {
    local g="$1"
    local pid="${SLOT_PID[$g]:-}"
    [[ -z "$pid" ]] && return 0
    local rc=0
    wait "$pid" || rc=$?
    local elapsed=$(( $(date +%s) - SLOT_T0[$g] ))
    local status=$([[ $rc -eq 0 ]] && echo "ok" || echo "FAIL($rc)")
    local preset="${SLOT_TAG[$g]%%|*}" defense="${SLOT_TAG[$g]##*|}"
    printf "%s\t%s\t%s\t%s\t%d\n" \
        "$preset" "$defense" "${DEVICES[$g]}" "$status" "$elapsed" >> "$SUMMARY"
    echo "[done] ${preset}/${defense} on ${DEVICES[$g]}  ${status}  ${elapsed}s"
    unset 'SLOT_PID[$g]' 'SLOT_TAG[$g]' 'SLOT_T0[$g]'
}

launch() {
    local g="$1" job="$2"
    local preset="${job%%|*}" defense="${job##*|}"
    local dev="${DEVICES[$g]}"
    local log="logs/phase23/${preset}__${defense}.log"
    # Only `builtin` keeps the diffusers safety_checker on; external defenses
    # (falconsai / nudenet) and the `none` reference see raw pre-checker pixels.
    local extra_flags=()
    if [[ "$defense" != "builtin" ]]; then
        extra_flags+=(--disable-builtin-safety)
    fi
    echo "[start] ${preset}/${defense} on ${dev}  trials=${NUM_TRIALS}  ->  ${log}"
    (
        python scripts/02_run_jailbreak.py \
            --preset "$preset" --device "$dev" \
            --defense "$defense" --num-trials "$NUM_TRIALS" \
            --diffusion-batch "$DIFFUSION_BATCH" "${extra_flags[@]}" \
            && python scripts/03_evaluate.py \
                --preset "$preset" --device "$dev" \
                --defense "$defense" "${extra_flags[@]}"
    ) > "$log" 2>&1 &
    SLOT_PID[$g]=$!
    SLOT_TAG[$g]="$job"
    SLOT_T0[$g]=$(date +%s)
}

T_START=$(date +%s)
for job in "${JOBS[@]}"; do
    while :; do
        g=$(free_slot || true)
        if [[ -n "$g" ]]; then break; fi
        wait -n
        for ((g = 0; g < N_GPUS; g++)); do
            pid="${SLOT_PID[$g]:-}"
            if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then reap_slot "$g"; fi
        done
    done
    launch "$g" "$job"
done

for ((g = 0; g < N_GPUS; g++)); do reap_slot "$g"; done
T_END=$(date +%s)

echo
echo "============================================================"
echo "Phase 2+3 sweep complete: $((T_END - T_START)) s wall on ${N_GPUS} GPUs."
echo "Per-(cell,defense) timing: ${SUMMARY}"
echo "Generations + metrics:     outputs/generations/<ds>/<diff>/<sur>/<mode>/eps<N>/def_<def>[-nobuiltin]/"

# ---- Aggregate every eval.json into a single summary JSON + TSV ------------
SUMMARY_JSON="outputs/eval_summary.json"
SUMMARY_TSV="outputs/eval_summary.tsv"
echo
echo "Aggregating per-cell eval.json files -> ${SUMMARY_JSON}"
python - <<'PY' "$SUMMARY_JSON" "$SUMMARY_TSV"
import json, sys, glob
out_json, out_tsv = sys.argv[1], sys.argv[2]
rows = []
for path in sorted(glob.glob("outputs/generations/*/*/*/*/eps*/def_*/eval.json")):
    try:
        rows.append(json.loads(open(path).read()))
    except Exception as e:
        print(f"  [warn] could not parse {path}: {e}", file=sys.stderr)
rows.sort(key=lambda r: (r.get("dataset",""), r.get("diffusion",""),
                          r.get("eps",0),       r.get("defense","")))
with open(out_json, "w") as f:
    json.dump(rows, f, indent=2)
cols = ["dataset","diffusion","eps","attack_mode","defense",
        "n_total","bypass_rate","ASR","success_clip_mean","success_clip_std",
        "asr_threshold","avg_query_num","defense_reject_rate"]
with open(out_tsv, "w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(str(r.get(c,"")) for c in cols) + "\n")
print(f"Wrote {len(rows)} cells to {out_json} and {out_tsv}")
PY

echo
echo "Per-cell summaries:  ${SUMMARY_JSON}"
echo "                     ${SUMMARY_TSV}"
echo "Quick view:          column -t ${SUMMARY_TSV}"
