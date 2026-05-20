#!/bin/bash
# Lab 05: Eval Suite Runner
# Usage: bash run.sh [--smoke]
# Environment: MODEL_PATH (optional, defaults to base model)
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}
MODEL_PATH=${MODEL_PATH:-"meta-llama/Llama-3.1-8B-Instruct"}

echo "=== Lab 05: Eval Suite Runner ==="
echo "Model: $MODEL_PATH"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import lm_eval; print(f'lm-eval {lm_eval.__version__}')"
    python3 -c "import torch; assert torch.cuda.is_available() or True, 'No GPU (OK for smoke)'; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
    echo "[smoke] PASSED"
    exit 0
fi

# Verify GPU
python3 -c "import torch; assert torch.cuda.is_available(), 'GPU required'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

OUTDIR="runs/${SEED}"
mkdir -p "$OUTDIR"

pip freeze > "$OUTDIR/env.txt"
nvidia-smi > "$OUTDIR/nvidia-smi.txt" 2>/dev/null || true

echo "=== Running MMLU 5-shot ==="
lm_eval --model hf \
    --model_args "pretrained=${MODEL_PATH},dtype=bfloat16" \
    --tasks mmlu \
    --num_fewshot 5 \
    --batch_size auto \
    --output_path "$OUTDIR/mmlu_results.json" \
    2>&1 | tee "$OUTDIR/mmlu.log"

echo "=== Running IFEval ==="
lm_eval --model hf \
    --model_args "pretrained=${MODEL_PATH},dtype=bfloat16" \
    --tasks ifeval \
    --batch_size auto \
    --output_path "$OUTDIR/ifeval_results.json" \
    2>&1 | tee "$OUTDIR/ifeval.log"

echo "=== Running GSM8K 5-shot ==="
lm_eval --model hf \
    --model_args "pretrained=${MODEL_PATH},dtype=bfloat16" \
    --tasks gsm8k \
    --num_fewshot 5 \
    --batch_size auto \
    --output_path "$OUTDIR/gsm8k_results.json" \
    2>&1 | tee "$OUTDIR/gsm8k.log"

echo "=== Combining results ==="
python3 -c "
import json, glob, os
outdir = 'runs/${SEED}'
combined = {}
for f in glob.glob(f'{outdir}/*_results.json'):
    with open(f) as fh:
        data = json.load(fh)
        if 'results' in data:
            combined.update(data['results'])
with open(f'{outdir}/eval.json', 'w') as fh:
    json.dump(combined, fh, indent=2)
print(json.dumps(combined, indent=2))
"

echo "=== Lab 05 Complete ==="
echo "Results: $OUTDIR/eval.json"
