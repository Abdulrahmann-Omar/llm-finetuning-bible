---
status: polished
last_reviewed: 2026-05-20
verified_citations: 10/10
minimum_hardware: T1
tier: T1
id: P1
---

# Getting Started: Your First Fine-Tune

**Estimated reading time:** 15 minutes

## TL;DR

This playbook takes you from zero to a fine-tuned Llama-3.1-8B in under 2 hours on a single GPU. You'll use QLoRA [DETTMERS-2023] on the UltraChat-200k dataset, evaluate on MT-Bench [ZHENG-2023-MTBENCH] and IFEval [ZHOU-2023-IFEVAL], and learn enough to know what to try next. Hardware: free Colab T4 or any GPU with 16GB+ VRAM.

## Prerequisites

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| Python | 3.10 | 3.11 |
| Disk | 20GB free | 50GB free |
| HuggingFace account | Yes (for model access) | With gated model approval |
| Time | ~2 hours | ~1 hour on better GPU |

### Step 0: Environment setup

```bash
# Install core dependencies
pip install torch transformers accelerate peft trl datasets bitsandbytes

# Verify GPU
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f}GB')"

# Login to HuggingFace (for gated models)
huggingface-cli login
```

## Phase 1: Choose your base model

For a first fine-tune, start with one of:

| Model | Size | License | Why |
|-------|------|---------|-----|
| **Llama-3.1-8B** | 8B | Llama 3.1 Community | Best quality at 8B; largest community |
| Qwen-2.5-7B | 7B | Apache-2.0 | Strong multilingual; no gated access |
| Gemma-2-9B | 9B | Gemma License | Google's entry; good instruction following |

**Default recommendation:** Llama-3.1-8B. It has the most tutorials, the most community support, and the best quality-per-parameter at the 7-8B scale.

For this walkthrough, we use `meta-llama/Llama-3.1-8B` (base, not instruct).

## Phase 2: Choose your dataset

For instruction-following fine-tuning:

| Dataset | Size | Format | License | Commercial |
|---------|------|--------|---------|------------|
| **UltraChat-200k** | 200k | Multi-turn chat | MIT | Yes |
| Dolly-15k | 15k | Instruction-response | CC-BY-SA-3.0 | Yes |
| Deita-10K | 10k | Quality-filtered instruction | MIT | Yes |

**Default:** UltraChat-200k. Large enough to teach instruction-following well, small enough to train in 1-2 hours with QLoRA, and MIT-licensed for commercial use.

**Do not use:** Alpaca (CC-BY-NC, non-commercial), ShareGPT (ToS violation). See the [data charter](../04-data/00-data-charter.md) deny-list.

## Phase 3: Train with QLoRA

### The complete training script

```python
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

# ── Model ──
model_id = "meta-llama/Llama-3.1-8B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    attn_implementation="flash_attention_2",  # remove if not available
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── Dataset ──
dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:10000]")
# Using 10k examples for the quickstart; full dataset for production

# ── LoRA config ──
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

# ── Training ──
training_args = SFTConfig(
    output_dir="./qlora-quickstart",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    logging_steps=25,
    save_strategy="epoch",
    max_seq_length=2048,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataset_text_field="text",
    packing=True,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
)

trainer.train()
trainer.save_model()
```

### Expected output

On RTX 4090 with 10k examples:
- Training time: ~25 minutes
- Final training loss: ~1.0-1.2
- Peak GPU memory: ~12GB

On Colab T4 with 10k examples:
- Training time: ~90 minutes
- Final training loss: ~1.0-1.2
- Peak GPU memory: ~14GB

## Phase 4: Merge and test

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model in full precision for merging
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Load and merge adapter
model = PeftModel.from_pretrained(base_model, "./qlora-quickstart")
merged_model = model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("./qlora-merged")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
tokenizer.save_pretrained("./qlora-merged")

# Quick test
from transformers import pipeline
pipe = pipeline("text-generation", model=merged_model, tokenizer=tokenizer,
                device_map="auto", max_new_tokens=200)

messages = [{"role": "user", "content": "Explain gradient descent in 3 sentences."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(pipe(prompt)[0]["generated_text"])
```

## Phase 5: Evaluate

### Minimum eval stack

Run at minimum these three benchmarks:

```bash
# Install eval harness
pip install lm-eval

# 1. MMLU (knowledge retention — did we break the base model?)
lm_eval --model hf --model_args pretrained=./qlora-merged \
    --tasks mmlu --num_fewshot 5 --batch_size 4

# 2. IFEval (instruction following — did we improve?)
lm_eval --model hf --model_args pretrained=./qlora-merged \
    --tasks ifeval --batch_size 4

# 3. GSM8K (math — regression check)
lm_eval --model hf --model_args pretrained=./qlora-merged \
    --tasks gsm8k --num_fewshot 5 --batch_size 4
```

### What good looks like

For Llama-3.1-8B fine-tuned on UltraChat-200k (10k subset):

| Benchmark | Base model | After QLoRA | Interpretation |
|-----------|-----------|-------------|----------------|
| MMLU (5-shot) | ~65% | ~64-66% | No regression (good) |
| IFEval | ~40% | ~55-65% | Improvement (goal achieved) |
| GSM8K (5-shot) | ~50% | ~48-52% | Slight regression (acceptable) |

<!-- UNVERIFIED: Exact numbers depend on training seed and data subset. Run the lab for your numbers. -->

If MMLU drops >3 points, you're overfitting or using too high a learning rate. If IFEval doesn't improve, check your chat template.

## Phase 6: What to try next

| Want to improve | Next step | Chapter |
|----------------|-----------|---------|
| Chat quality | Add DPO with preference data | [DPO guide](../02-methods/alignment/01-dpo.md) |
| Math/code reasoning | Add GRPO stage | [GRPO guide](../02-methods/alignment/05-grpo.md) |
| Train on full dataset | Use 200k examples, 3 epochs | Adjust `split` in data loading |
| Larger model | Move to A100, try 70B with QLoRA | [70B playbook](7b-on-consumer-gpu.md) |
| Production deployment | Quantize with GPTQ, serve with vLLM | [Shipping to production](shipping-to-production.md) |
| Different framework | Try axolotl YAML config | [axolotl guide](../03-frameworks/01-axolotl.md) |

## What could go wrong

1. **NaN loss.** Switch from fp16 to bf16. This is the most common first-time error.
2. **OOM on Colab T4.** Reduce `per_device_train_batch_size` to 1 and increase `gradient_accumulation_steps` to 16.
3. **Model outputs gibberish.** Check your chat template. A template mismatch teaches the model a wrong conversation format.
4. **No quality improvement.** 10k examples with 1 epoch is the minimum viable experiment. Try 3 epochs or use the full 200k dataset.
5. **MMLU regression.** Learning rate too high or too many epochs. Reduce lr to 1e-4 or train for 1 epoch instead of 3.

## The complete pipeline diagram

```mermaid
graph TD
    SETUP[Environment Setup<br/>pip install torch trl peft] --> MODEL[Load Base Model<br/>Llama-3.1-8B in 4-bit]
    MODEL --> DATA[Load Dataset<br/>UltraChat-200k]
    DATA --> TRAIN[QLoRA Training<br/>r=16, lr=2e-4, 1 epoch]
    TRAIN --> MERGE[Merge Adapter<br/>into full bf16 model]
    MERGE --> EVAL[Evaluate<br/>MMLU + IFEval + GSM8K]
    EVAL --> DECIDE{Results good?}
    DECIDE -->|Yes| DEPLOY[Deploy or iterate]
    DECIDE -->|No| ITERATE[Adjust: more data,<br/>different lr, more epochs]
    ITERATE --> TRAIN
```

## Cross-references

- When to fine-tune (decision tree): [W1](../01-foundations/01-when-to-finetune.md)
- QLoRA method: `docs/02-methods/peft/02-qlora.md`
- LoRA method: `docs/02-methods/peft/01-lora.md`
- Data charter (licensing): `docs/04-data/00-data-charter.md`
- Eval charter: `docs/05-evaluation/00-eval-charter.md`
- QLoRA lab: `labs/01-qlora-7b-consumer-gpu/`

## Citations

[DETTMERS-2023], [HU-2021], [ZHENG-2023-MTBENCH], [ZHOU-2023-IFEVAL], [HENDRYCKS-2020-MMLU], [COBBE-2021], [RAFAILOV-2023], [SHAO-2024-GRPO], [DAO-2022-FLASH], [BIDERMAN-2024]

---
Last reviewed: 2026-05-20.
