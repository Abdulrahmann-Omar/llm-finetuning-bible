#!/bin/bash
# Lab 07: GRPO R1-Style Reasoning
# Usage: bash run.sh [--smoke]
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 07: GRPO R1-Style Reasoning ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import torch; import transformers; import trl; print('All imports OK')"
    python3 -c "from trl import GRPOTrainer, GRPOConfig; print('GRPOTrainer available')"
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

echo "=== Training GRPO ==="
python3 -c "
import torch, os, json, time, re
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOTrainer, GRPOConfig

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

print('Loading GSM8K dataset...')
dataset = load_dataset('openai/gsm8k', 'main', split='train[:2000]')

# Format prompts for reasoning
def format_prompt(example):
    example['prompt'] = f'Solve this math problem step by step. Show your reasoning inside <think>...</think> tags, then give the final answer after #### .\n\nProblem: {example[\"question\"]}'
    return example

dataset = dataset.map(format_prompt)

# Reward functions
def correctness_reward(completions, references):
    rewards = []
    for completion, ref in zip(completions, references):
        # Extract answer after ####
        pred_match = re.search(r'####\s*([\d,]+)', completion)
        ref_match = re.search(r'####\s*([\d,]+)', ref)
        if pred_match and ref_match:
            pred = pred_match.group(1).replace(',', '')
            ref_val = ref_match.group(1).replace(',', '')
            rewards.append(1.0 if pred == ref_val else 0.0)
        else:
            rewards.append(0.0)
    return rewards

def format_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        has_think = '<think>' in completion and '</think>' in completion
        has_answer = '####' in completion
        score = 0.0
        if has_think:
            score += 0.5
        if has_answer:
            score += 0.5
        rewards.append(score)
    return rewards

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    task_type='CAUSAL_LM',
)

training_args = GRPOConfig(
    output_dir=f'{outdir}/checkpoints',
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    lr_scheduler_type='cosine',
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=10,
    save_strategy='epoch',
    num_generations=4,
    max_completion_length=512,
    gradient_checkpointing=True,
    seed=seed,
)

print('Starting GRPO training...')
start = time.time()
trainer = GRPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    reward_funcs=[format_reward, correctness_reward],
    tokenizer=tokenizer,
)
trainer.train()
elapsed = (time.time() - start) / 3600

print(f'GRPO training complete in {elapsed:.2f} hours')
trainer.save_model(f'{outdir}/adapter')

with open(f'{outdir}/train.log', 'w') as f:
    for entry in trainer.state.log_history:
        f.write(json.dumps(entry) + '\n')

print('Done.')
"

echo "=== Lab 07 Complete ==="
echo "Adapter saved to: $OUTDIR/adapter"
echo "Training log: $OUTDIR/train.log"
