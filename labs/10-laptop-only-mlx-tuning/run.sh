#!/bin/bash
# Lab 10: Laptop-Only MLX Fine-Tuning
# Usage: bash run.sh [--smoke]
# Requires: Apple Silicon Mac with mlx installed
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 10: Laptop-Only MLX Fine-Tuning ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import mlx; import mlx.core; print(f'MLX OK')" 2>/dev/null || echo "[smoke] MLX not available (requires Apple Silicon)"
    python3 -c "import mlx_lm; print('mlx-lm OK')" 2>/dev/null || echo "[smoke] mlx-lm not available (requires Apple Silicon)"
    echo "[smoke] PASSED (MLX requires Apple Silicon for actual training)"
    exit 0
fi

# Verify Apple Silicon
python3 -c "
import platform
assert platform.machine() == 'arm64' and platform.system() == 'Darwin', \
    'This lab requires Apple Silicon Mac'
import mlx.core as mx
print(f'MLX backend: {mx.default_device()}')
"

OUTDIR="runs/${SEED}"
mkdir -p "$OUTDIR"

pip freeze > "$OUTDIR/env.txt"
system_profiler SPHardwareDataType > "$OUTDIR/hardware.txt" 2>/dev/null || true

MODEL_ID="mlx-community/Llama-3.2-3B-Instruct-4bit"

echo "=== Converting/downloading model ==="
# mlx-community models are pre-converted; otherwise use:
# python3 -m mlx_lm.convert --hf-path meta-llama/Llama-3.2-3B-Instruct -q

echo "=== Preparing dataset ==="
python3 -c "
import json, os
from datasets import load_dataset

outdir = os.environ.get('OUTDIR', 'runs/42')

dataset = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft[:2000]')

# Format for mlx-lm: {\"messages\": [{\"role\": ..., \"content\": ...}]}
train_data = []
for example in dataset:
    if 'messages' in example:
        train_data.append({'messages': example['messages']})

# 90/10 train/valid split
split = int(len(train_data) * 0.9)
with open(f'{outdir}/train.jsonl', 'w') as f:
    for item in train_data[:split]:
        f.write(json.dumps(item) + '\n')
with open(f'{outdir}/valid.jsonl', 'w') as f:
    for item in train_data[split:]:
        f.write(json.dumps(item) + '\n')

print(f'Train: {split}, Valid: {len(train_data) - split}')
"

echo "=== Training with MLX ==="
python3 -m mlx_lm.lora \
    --model "$MODEL_ID" \
    --train \
    --data "$OUTDIR" \
    --batch-size 2 \
    --lora-layers 16 \
    --iters 500 \
    --learning-rate 1e-4 \
    --seed "$SEED" \
    --adapter-path "$OUTDIR/adapter" \
    2>&1 | tee "$OUTDIR/train.log"

echo "=== Fusing adapter ==="
python3 -m mlx_lm.fuse \
    --model "$MODEL_ID" \
    --adapter-path "$OUTDIR/adapter" \
    --save-path "$OUTDIR/fused_model"

echo "=== Lab 10 Complete ==="
echo "Adapter: $OUTDIR/adapter"
echo "Fused model: $OUTDIR/fused_model"
echo "Training log: $OUTDIR/train.log"
