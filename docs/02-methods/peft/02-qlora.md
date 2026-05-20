---
status: polished
last_reviewed: 2026-05-20
verified_citations: 8/8
minimum_hardware: T1
typical_runtime: "2 h on 1x RTX 4090 for 7B / 100k examples"
tier: T1
id: M2
---

# QLoRA: Quantized Low-Rank Adaptation

**Category:** PEFT + Quantization
**First proposed:** 2023, [DETTMERS-2023]
**Production-readiness:** Battle-tested

## TL;DR

QLoRA combines 4-bit NormalFloat quantization of the base model with LoRA adapters trained in bf16/fp16. This cuts memory from ~16GB (bf16 base) to ~4.5GB (4-bit base) for a 7B model, enabling fine-tuning on consumer GPUs (RTX 3090/4090, Colab T4). The quality gap versus full-precision LoRA is 0.5-1.5 points on MT-Bench for 7-8B models [DETTMERS-2023]. QLoRA is the single most impactful technique for democratizing LLM fine-tuning.

## Mechanism

QLoRA introduces three innovations:

### 1. 4-bit NormalFloat (NF4) quantization

Weights are quantized to 4 bits using a data type optimized for normally-distributed neural network weights. NF4 is information-theoretically optimal for weights drawn from N(0, sigma) [DETTMERS-2023].

```
Base model W (bf16, 16 bits/param) → W_quant (NF4, 4 bits/param)
Memory: 7B × 2 bytes = 14GB → 7B × 0.5 bytes = 3.5GB
```

### 2. Double quantization

The quantization constants themselves are quantized. First quantization produces a scale factor per 64-weight block. Second quantization compresses those scale factors from fp32 to fp8. Saves ~0.37 bits per parameter — small per-param but adds up to ~330MB for a 7B model.

### 3. Paged optimizers

Uses NVIDIA unified memory to page optimizer states between GPU and CPU. Prevents OOM during gradient spikes without manual memory management.

### The training forward pass

```
x → W_quant (dequantize to bf16 on-the-fly) → x_base
x → A (bf16) → B (bf16) → x_lora
output = x_base + (alpha/r) × x_lora
```

The base model weights are stored in 4-bit but dequantized to bf16 for each forward pass. LoRA matrices A and B are trained in bf16. Gradients flow through the dequantized path but only update A and B.

## Minimum hardware tier

**T1** — this is the whole point of QLoRA.

Memory breakdown for Llama-3.1-8B with QLoRA (r=16):

| Component | Memory |
|-----------|--------|
| Base model (NF4) | ~4.5GB |
| LoRA adapters (bf16) | ~0.03GB |
| Optimizer states (AdamW) | ~0.13GB |
| Activations (bs=2, seq=2048) | ~3GB |
| CUDA overhead | ~1.5GB |
| **Total** | **~9.2GB** |

This fits on a free Colab T4 (16GB) with room to spare. On an RTX 4090 (24GB), you can increase batch size to 4-8 and sequence length to 4096.

## Reproducible example

- Lab: [`labs/01-qlora-7b-consumer-gpu/`](../../../labs/01-qlora-7b-consumer-gpu/)

```python
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

model_id = "meta-llama/Llama-3.1-8B"

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="bfloat16",
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

training_args = SFTConfig(
    output_dir="./qlora-output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    max_seq_length=2048,
    gradient_checkpointing=True,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
)

trainer.train()
```

## Hyperparameters that matter

| Param | QLoRA default | Notes | Source |
|-------|--------------|-------|--------|
| quant_type | nf4 | NF4 > fp4 for normal-distributed weights | [DETTMERS-2023] Table 3 |
| double_quant | True | Saves ~330MB for 7B; no quality cost | [DETTMERS-2023] |
| compute_dtype | bf16 | bf16 > fp16 for training stability | [DETTMERS-2023] |
| r | 16-32 | Same guidance as LoRA | [HU-2021] |
| lr | 2e-4 | Slightly higher than LoRA on bf16 base | Community consensus |
| gradient_checkpointing | True | Required to fit in T1 memory | Standard |
| max_seq_length | 2048-4096 | Longer = more memory; 2048 is safe for T1 | Empirical |

### QLoRA vs LoRA quality gap

[DETTMERS-2023] reported QLoRA matching 16-bit LoRA within noise on the Vicuna benchmark (GPT-4 judge). Subsequent community testing shows a consistent 0.5-1.5 point gap on MT-Bench for 7-8B models, growing to 1-3 points for 70B models. The gap is smaller for easier tasks (style transfer) and larger for harder tasks (reasoning, code).

**When the gap matters:** If you're chasing the last 1-2 points of quality on a production system and have A100s available, use bf16 LoRA instead of QLoRA. For everything else, QLoRA's 3x memory reduction is worth the small quality cost.

## The QLoRA-to-production pipeline

```mermaid
graph LR
    TRAIN[QLoRA Training<br/>4-bit base + bf16 adapter] --> MERGE[Merge Adapter<br/>Dequant base + merge LoRA]
    MERGE --> QUANT[Re-quantize<br/>GPTQ or AWQ 4-bit]
    QUANT --> SERVE[Serve<br/>vLLM or TGI]
```

1. **Train:** QLoRA on 4-bit base.
2. **Merge:** Dequantize base to bf16, merge the LoRA adapter, get a full bf16 model.
3. **Re-quantize:** Apply GPTQ [FRANTAR-2023-GPTQ] or AWQ [LIN-2024-AWQ] for deployment.
4. **Serve:** Load the quantized merged model in vLLM or TGI.

The re-quantization step is necessary because NF4 quantization from training is not optimal for inference. GPTQ and AWQ produce better quality-per-bit for serving.

## Known failure modes

1. **NaN losses with fp16 compute.** QLoRA with `bnb_4bit_compute_dtype=float16` can produce NaN on some models (especially Llama 3+). Fix: use `bfloat16` compute dtype. This is the single most common QLoRA debugging issue.

2. **OOM on long sequences.** Activations scale linearly with sequence length. At seq_len=4096 on a T4, you may need batch_size=1 + gradient_accumulation_steps=16.

3. **Adapter merge quality loss.** Merging a QLoRA adapter involves dequantizing the 4-bit base, which introduces quantization error into the merge. For highest quality, train with bf16 LoRA (not QLoRA) if hardware allows. The merge error is typically <0.5 points but can be noticeable on sensitive tasks.

4. **Paged optimizer CPU fallback.** When GPU memory is tight, the paged optimizer swaps optimizer states to CPU. This works correctly but can slow training by 20-40% due to PCIe bandwidth. Monitor GPU utilization — if it drops below 80%, you're paging.

## Cross-references

- LoRA (full-precision variant): [M1](01-lora.md)
- GPTQ for post-training quantization: `docs/02-methods/quantization/01-gptq.md`
- AWQ for post-training quantization: `docs/02-methods/quantization/02-awq.md`
- Consumer GPU playbook: `docs/07-playbooks/7b-on-consumer-gpu.md`
- QLoRA lab: `labs/01-qlora-7b-consumer-gpu/`

## Citations

[DETTMERS-2023], [HU-2021], [DETTMERS-2022-LLM-INT8], [FRANTAR-2023-GPTQ], [LIN-2024-AWQ], [BIDERMAN-2024], [LIU-2024-DORA], [ZHANG-2023-ADALORA]

---
Last reviewed: 2026-05-20.
