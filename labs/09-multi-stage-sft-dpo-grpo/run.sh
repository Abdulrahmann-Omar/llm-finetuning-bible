#!/bin/bash
# Lab 09: Multi-Stage SFT → DPO → GRPO Pipeline
# Usage: bash run.sh [--smoke] [--stage sft|dpo|grpo]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}
STAGE=${2:-"all"}

echo "=== Lab 09: Multi-Stage SFT → DPO → GRPO ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import torch; import transformers; import peft; import trl; import bitsandbytes; print('All imports OK')"
    python3 -c "from trl import SFTTrainer, DPOTrainer, GRPOTrainer; print('All trainers available')"
    python3 -c "import torch; assert torch.cuda.is_available() or True, 'No GPU (OK for smoke)'; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"
    echo "[smoke] PASSED"
    exit 0
fi

if [ "$1" = "--stage" ]; then
    STAGE="$2"
fi

# Verify GPU
python3 -c "import torch; assert torch.cuda.is_available(), 'GPU required'; print(f'GPU: {torch.cuda.get_device_name(0)}')"

OUTDIR="runs/${SEED}"
mkdir -p "$OUTDIR"

pip freeze > "$OUTDIR/env.txt"
nvidia-smi > "$OUTDIR/nvidia-smi.txt" 2>/dev/null || true

run_sft() {
echo "=== Stage 1: SFT ==="
python3 -c "
import torch, os, json, time
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

seed = int(os.environ.get('SEED', 42))
torch.manual_seed(seed)
model_id = 'meta-llama/Llama-3.1-8B'
outdir = f'runs/{seed}'

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft[:10000]')

peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM')

args = SFTConfig(output_dir=f'{outdir}/sft_checkpoints', num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=2e-4,
    lr_scheduler_type='cosine', warmup_ratio=0.05, bf16=True, logging_steps=25,
    save_strategy='epoch', max_seq_length=2048, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False}, seed=seed, packing=True)

start = time.time()
trainer = SFTTrainer(model=model, args=args, train_dataset=dataset,
    peft_config=peft_config, tokenizer=tokenizer)
trainer.train()
print(f'SFT complete in {(time.time()-start)/3600:.2f}h')
trainer.save_model(f'{outdir}/sft_adapter')
trainer.model.save_pretrained(f'{outdir}/sft_merged')
"
}

run_dpo() {
echo "=== Stage 2: DPO ==="
python3 -c "
import torch, os, json, time
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig

seed = int(os.environ.get('SEED', 42))
torch.manual_seed(seed)
outdir = f'runs/{seed}'

# Load SFT model (or base if SFT adapter not found)
import os.path
if os.path.exists(f'{outdir}/sft_merged'):
    model_id = f'{outdir}/sft_merged'
    print(f'Loading SFT-tuned model from {model_id}')
else:
    model_id = 'meta-llama/Llama-3.1-8B-Instruct'
    print(f'SFT adapter not found, using {model_id}')

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset('argilla/ultrafeedback-binarized-preferences-cleaned', split='train[:5000]')

peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM')

args = DPOConfig(output_dir=f'{outdir}/dpo_checkpoints', num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=4, learning_rate=5e-5,
    lr_scheduler_type='cosine', warmup_ratio=0.1, beta=0.1, bf16=True, logging_steps=25,
    save_strategy='epoch', max_length=1024, max_prompt_length=512,
    gradient_checkpointing=True, seed=seed)

start = time.time()
trainer = DPOTrainer(model=model, args=args, train_dataset=dataset,
    peft_config=peft_config, tokenizer=tokenizer)
trainer.train()
print(f'DPO complete in {(time.time()-start)/3600:.2f}h')
trainer.save_model(f'{outdir}/dpo_adapter')
"
}

run_grpo() {
echo "=== Stage 3: GRPO ==="
python3 -c "
import torch, os, json, time, re
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig

seed = int(os.environ.get('SEED', 42))
torch.manual_seed(seed)
outdir = f'runs/{seed}'

model_id = 'meta-llama/Llama-3.1-8B-Instruct'
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map='auto')
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

dataset = load_dataset('openai/gsm8k', 'main', split='train[:2000]')

def format_prompt(example):
    example['prompt'] = f'Solve step by step inside <think>...</think>, then answer after ####.\n\nProblem: {example[\"question\"]}'
    return example
dataset = dataset.map(format_prompt)

def format_reward(completions, **kwargs):
    return [0.5 * ('<think>' in c and '</think>' in c) + 0.5 * ('####' in c) for c in completions]

peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM')

args = GRPOConfig(output_dir=f'{outdir}/grpo_checkpoints', num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=4, learning_rate=1e-5,
    lr_scheduler_type='cosine', warmup_ratio=0.1, bf16=True, logging_steps=10,
    save_strategy='epoch', num_generations=4, max_completion_length=512,
    gradient_checkpointing=True, seed=seed)

start = time.time()
trainer = GRPOTrainer(model=model, args=args, train_dataset=dataset,
    peft_config=peft_config, reward_funcs=[format_reward], tokenizer=tokenizer)
trainer.train()
print(f'GRPO complete in {(time.time()-start)/3600:.2f}h')
trainer.save_model(f'{outdir}/grpo_adapter')
"
}

case "${STAGE}" in
    sft)  run_sft ;;
    dpo)  run_dpo ;;
    grpo) run_grpo ;;
    all)  run_sft && run_dpo && run_grpo ;;
    *)    echo "Unknown stage: $STAGE (use sft, dpo, grpo, or all)"; exit 1 ;;
esac

echo "=== Lab 09 Complete ==="
echo "Adapters: $OUTDIR/{sft,dpo,grpo}_adapter"
