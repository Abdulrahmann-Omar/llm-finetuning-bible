#!/bin/bash
# Lab 03: Axolotl YAML Walkthrough
# Usage: bash run.sh [--smoke]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 03: Axolotl YAML Walkthrough ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import axolotl; print(f'axolotl {axolotl.__version__}')"
    python3 -c "import torch; assert torch.cuda.is_available() or True, 'No GPU (OK for smoke)'; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
    python3 -c "import yaml; cfg = yaml.safe_load(open('config.yml')); print(f'Config OK: {cfg[\"base_model\"]}')"
    echo "[smoke] PASSED"
    exit 0
fi

# Verify GPU
python3 -c "import torch; assert torch.cuda.is_available(), 'GPU required'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

OUTDIR="runs/${SEED}"
mkdir -p "$OUTDIR"

# Save environment
pip freeze > "$OUTDIR/env.txt"
nvidia-smi > "$OUTDIR/nvidia-smi.txt" 2>/dev/null || true

echo "=== Preprocessing ==="
SEED=$SEED accelerate launch -m axolotl.cli.preprocess config.yml

echo "=== Training ==="
SEED=$SEED accelerate launch -m axolotl.cli.train config.yml

# Save training log
cp "${OUTDIR}/checkpoints/trainer_state.json" "$OUTDIR/train.log" 2>/dev/null || true

echo "=== Lab 03 Complete ==="
echo "Checkpoints: $OUTDIR/checkpoints"
echo "Training log: $OUTDIR/train.log"
