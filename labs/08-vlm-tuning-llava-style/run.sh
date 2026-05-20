#!/bin/bash
# Lab 08: VLM Fine-Tuning (LLaVA-Style)
# Usage: bash run.sh [--smoke]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 08: VLM Fine-Tuning (LLaVA-Style) ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import torch; import transformers; import peft; import trl; print('All imports OK')"
    python3 -c "from transformers import LlavaForConditionalGeneration; print('LLaVA model class available')"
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

echo "=== Training VLM ==="
python3 -c "
import torch, os, json, time
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

seed = int(os.environ.get('SEED', 42))
torch.manual_seed(seed)

model_id = 'llava-hf/llava-1.5-7b-hf'
outdir = f'runs/{seed}'

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print('Loading VLM model...')
model = LlavaForConditionalGeneration.from_pretrained(
    model_id, quantization_config=bnb_config, device_map='auto'
)
processor = AutoProcessor.from_pretrained(model_id)

print('Loading image-text dataset (2k subset)...')
dataset = load_dataset('HuggingFaceM4/llava-instruct-mix-vsft', split='train[:2000]')

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM',
)

training_args = SFTConfig(
    output_dir=f'{outdir}/checkpoints',
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    lr_scheduler_type='cosine',
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=25,
    save_strategy='epoch',
    max_seq_length=2048,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False},
    seed=seed,
    dataset_kwargs={'skip_prepare_dataset': True},
)

print('Starting VLM fine-tuning...')
start = time.time()
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=processor.tokenizer,
)
trainer.train()
elapsed = (time.time() - start) / 3600

print(f'VLM training complete in {elapsed:.2f} hours')
trainer.save_model(f'{outdir}/adapter')

with open(f'{outdir}/train.log', 'w') as f:
    for entry in trainer.state.log_history:
        f.write(json.dumps(entry) + '\n')

print('Done.')
"

echo "=== Lab 08 Complete ==="
echo "Adapter saved to: $OUTDIR/adapter"
echo "Training log: $OUTDIR/train.log"
