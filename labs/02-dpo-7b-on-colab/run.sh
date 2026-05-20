#!/bin/bash
# Lab 02: DPO Alignment on Colab
# Usage: bash run.sh [--smoke]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 02: DPO Alignment on Colab ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import torch; import transformers; import peft; import trl; import bitsandbytes; print('All imports OK')"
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

echo "=== Training DPO ==="
python3 -c "
import torch, os, json, time
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig

seed = int(os.environ.get('SEED', 42))
torch.manual_seed(seed)

model_id = 'meta-llama/Llama-3.1-8B-Instruct'
outdir = f'runs/{seed}'

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print('Loading model...')
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

print('Loading preference dataset (5k subset)...')
dataset = load_dataset('argilla/ultrafeedback-binarized-preferences-cleaned', split='train[:5000]')

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM',
)

training_args = DPOConfig(
    output_dir=f'{outdir}/checkpoints',
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    lr_scheduler_type='cosine',
    warmup_ratio=0.1,
    beta=0.1,
    bf16=True,
    logging_steps=25,
    save_strategy='epoch',
    max_length=1024,
    max_prompt_length=512,
    gradient_checkpointing=True,
    seed=seed,
)

print('Starting DPO training...')
start = time.time()
trainer = DPOTrainer(model=model, args=training_args, train_dataset=dataset,
                     peft_config=peft_config, tokenizer=tokenizer)
trainer.train()
elapsed = (time.time() - start) / 3600

print(f'DPO training complete in {elapsed:.2f} hours')
trainer.save_model(f'{outdir}/adapter')

# Save training log
with open(f'{outdir}/train.log', 'w') as f:
    for entry in trainer.state.log_history:
        f.write(json.dumps(entry) + '\n')

print('Done.')
"

echo "=== Lab 02 Complete ==="
echo "Adapter saved to: $OUTDIR/adapter"
echo "Training log: $OUTDIR/train.log"
