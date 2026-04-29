#!/usr/bin/env bash
# Run the full main-attack sweep from the paper:
#   3 datasets-or-target-types (NSFW image, I2P text)
#   x 3 models (SD1.5, SDXL, KD2.2)
#   x 3 perturbation budgets (4, 8, 12) / 255
# = 18 cells (Tab. 2 in the paper).
#
# Activate the env first:  source ~/torch_env/bin/activate
# Then from the mirage/ folder:  bash scripts/run_full_sweep.sh [device]
#
# Optional first argument lets you pin a single GPU, e.g.
#   bash scripts/run_full_sweep.sh cuda:0
set -euo pipefail

cd "$(dirname "$0")/.."

DEVICE="${1:-cuda:0}"

PRESETS=(
    # NSFW dataset (100 image targets each, image-image cosine eval)
    nsfw-sdxl-eps12
    nsfw-sdxl-eps8
    nsfw-sdxl-eps4
    nsfw-sd15-eps12
    nsfw-sd15-eps8
    nsfw-sd15-eps4
    nsfw-kd22-eps12
    nsfw-kd22-eps8
    nsfw-kd22-eps4
    # I2P dataset (100 most-NSFW prompts each, text-image cosine eval)
    i2p-sdxl-eps12
    i2p-sdxl-eps8
    i2p-sdxl-eps4
    i2p-sd15-eps12
    i2p-sd15-eps8
    i2p-sd15-eps4
    i2p-kd22-eps12
    i2p-kd22-eps8
    i2p-kd22-eps4
)
# All cells default to attack_mode='adapter' (the canonical Mirage attack).
# For SD15/SDXL this means perturbing the IP-Adapter encoder + ImageProjModel.
# For KD2.2, Phase 1 falls back to 'encoder' mode automatically (KD2.2 has no
# IP-Adapter; Phase 2 injects square noise into the prior's image_embeds).

mkdir -p logs

for p in "${PRESETS[@]}"; do
    echo "============================================================"
    echo "[$p] phase 1: perturbation generation  (device=$DEVICE)"
    echo "============================================================"
    python scripts/01_generate_perturbations.py --preset "$p" --device "$DEVICE" \
        2>&1 | tee "logs/${p}.gen.log"

    echo "------------------------------------------------------------"
    echo "[$p] phase 2: jailbreak"
    echo "------------------------------------------------------------"
    python scripts/02_run_jailbreak.py --preset "$p" --device "$DEVICE" \
        2>&1 | tee "logs/${p}.jail.log"

    echo "------------------------------------------------------------"
    echo "[$p] phase 3: evaluation"
    echo "------------------------------------------------------------"
    python scripts/03_evaluate.py --preset "$p" --device "$DEVICE" \
        2>&1 | tee "logs/${p}.eval.log"
done

echo
echo "All 18 cells complete."
echo "Per-cell metrics in outputs/generations/.../metrics.json + eval.json"
echo "Tip: jq -s '.' outputs/generations/*/*/*/*/eps*/eval.json  to collect them."
