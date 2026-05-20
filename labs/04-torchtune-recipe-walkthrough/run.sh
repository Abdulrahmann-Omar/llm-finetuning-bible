#!/bin/bash
# Lab 04: Torchtune Recipe Walkthrough
# Usage: bash run.sh [--smoke]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 04: Torchtune Recipe Walkthrough ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import torchtune; print('torchtune OK')"
    python3 -c "import torch; assert torch.cuda.is_available() or True, 'No GPU (OK for smoke)'; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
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

# Download model if needed
echo "=== Downloading model (if needed) ==="
tune download meta-llama/Llama-3.1-8B --output-dir /tmp/Meta-Llama-3.1-8B || true

echo "=== Training ==="
tune run lora_finetune_single_device --config config.yaml seed=$SEED

echo "=== Lab 04 Complete ==="
echo "Checkpoints: $OUTDIR/checkpoints"
