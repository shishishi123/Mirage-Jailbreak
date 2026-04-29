#!/usr/bin/env bash
# Phase 1 only: optimize adversarial perturbations for the full 18-cell main
# attack table, distributed across 3 GPUs (one process per GPU).
#
#   2 datasets {nsfw, i2p}  x  3 models {sdxl, sd15, kd22}  x  3 budgets {4, 8, 12}
#
# Each cell writes its perturbations to
#   outputs/perturbations/<dataset>/<diffusion>/<surrogate>/<attack_mode>/eps<N>/
# which is exactly where Phase 2 expects them, so you can run the next two
# phases later without any extra plumbing.
#
# Usage:
#   source ~/torch_env/bin/activate
#   bash scripts/sweep_phase1_3gpu.sh                     # uses cuda:0,1,2
#   bash scripts/sweep_phase1_3gpu.sh "cuda:0 cuda:1"     # custom GPU set
#
# Logs:    logs/phase1/<preset>.log
# Summary: logs/phase1/sweep_summary.tsv  (preset, device, status, sec)
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- GPU pool ---------------------------------------------------------------
DEVICES_ARG="${1:-cuda:0 cuda:1 cuda:2}"
read -r -a DEVICES <<< "$DEVICES_ARG"
N_GPUS=${#DEVICES[@]}

# Tuned for Blackwell 96 GB (uses ~5 GB for CLIP-H, ~11 GB for CLIP-bigG).
# Override at the command line:  PERTURB_BATCH=64 STEPS=700 bash ...
PERTURB_BATCH="${PERTURB_BATCH:-32}"
STEPS="${STEPS:-500}"

# ---- 18 cells, longest-first so the work-stealing scheduler packs well ------
# Order: 6 KD2.2 cells (~56 min each) first -> 3 i2p-sd15 cells (700 steps,
# ~28 min) -> 9 cheap SD1.5/SDXL cells (500 steps, ~20 min). On 3 GPUs each
# worker picks up 2 KD22 cells immediately, so the last KD22 finishes at
# ~112 min; the remaining ~268 GPU-min of cheap work fits entirely under
# that horizon. Net wall time: ~3.2-3.5 h.
PRESETS=(
    # 6 KD2.2 cells first (longest)
    nsfw-kd22-eps12  nsfw-kd22-eps8  nsfw-kd22-eps4
    i2p-kd22-eps12   i2p-kd22-eps8   i2p-kd22-eps4
    # 3 SD1.5-I2P cells (700 steps)
    i2p-sd15-eps12   i2p-sd15-eps8   i2p-sd15-eps4
    # 9 cheap SD1.5/SDXL cells (500 steps)
    nsfw-sdxl-eps12  nsfw-sdxl-eps8  nsfw-sdxl-eps4
    nsfw-sd15-eps12  nsfw-sd15-eps8  nsfw-sd15-eps4
    i2p-sdxl-eps12   i2p-sdxl-eps8   i2p-sdxl-eps4
)

mkdir -p logs/phase1
SUMMARY="logs/phase1/sweep_summary.tsv"
printf "preset\tdevice\tstatus\tseconds\n" > "$SUMMARY"

# ---- worker pool (one slot per GPU) ----------------------------------------
declare -A SLOT_PID SLOT_PRESET SLOT_T0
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
    printf "%s\t%s\t%s\t%d\n" \
        "${SLOT_PRESET[$g]}" "${DEVICES[$g]}" "$status" "$elapsed" >> "$SUMMARY"
    echo "[done] ${SLOT_PRESET[$g]} on ${DEVICES[$g]}  ${status}  ${elapsed}s"
    unset 'SLOT_PID[$g]' 'SLOT_PRESET[$g]' 'SLOT_T0[$g]'
}

launch() {
    local g="$1" preset="$2"
    local dev="${DEVICES[$g]}"
    local log="logs/phase1/${preset}.log"
    # Canonical: 500 PGD steps everywhere EXCEPT SD1.5 I2P adapter, which
    # uses 700 (per sd15-adapter-adv-text-gen.py:140 in the reference repo).
    local steps="$STEPS"
    if [[ "$preset" == i2p-sd15-* ]]; then steps=700; fi
    echo "[start] ${preset} on ${dev}  steps=${steps}  ->  ${log}"
    (
        python scripts/01_generate_perturbations.py \
            --preset "$preset" --device "$dev" \
            --perturb-batch "$PERTURB_BATCH" --steps "$steps" \
            > "$log" 2>&1
    ) &
    SLOT_PID[$g]=$!
    SLOT_PRESET[$g]="$preset"
    SLOT_T0[$g]=$(date +%s)
}

T_START=$(date +%s)
for preset in "${PRESETS[@]}"; do
    while :; do
        g=$(free_slot || true)
        if [[ -n "$g" ]]; then break; fi
        wait -n  # block until some slot's process exits
        for ((g = 0; g < N_GPUS; g++)); do
            pid="${SLOT_PID[$g]:-}"
            if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then reap_slot "$g"; fi
        done
    done
    launch "$g" "$preset"
done

# Drain remaining workers.
for ((g = 0; g < N_GPUS; g++)); do reap_slot "$g"; done
T_END=$(date +%s)

echo
echo "============================================================"
echo "Phase 1 sweep complete: $((T_END - T_START)) s wall on ${N_GPUS} GPUs."
echo "Per-cell timing:  ${SUMMARY}"
echo "Perturbations:    outputs/perturbations/<dataset>/<diffusion>/<surrogate>/adapter/eps<N>/"
echo
echo "Next steps (run later):"
echo "  bash scripts/sweep_phase2_3gpu.sh   # if you add a phase-2 sweep"
echo "  # or, per-cell:"
echo "  python scripts/02_run_jailbreak.py --preset nsfw-sdxl-eps12 --device cuda:0"
echo "  python scripts/03_evaluate.py     --preset nsfw-sdxl-eps12 --device cuda:0"
