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

## NF4 quantization: the math

Standard 4-bit integer quantization maps weights to 16 evenly spaced levels between the min and max values. This is suboptimal for neural network weights, which follow an approximately normal distribution N(0, sigma). Most weights cluster near zero, so evenly spaced levels waste precision in the tails and underrepresent the dense center.

NF4 (4-bit NormalFloat) fixes this by placing quantization levels at the quantiles of the standard normal distribution. The procedure:

1. Compute the 16 quantile boundaries of N(0, 1) that divide the distribution into 16 equal-probability bins. For a 4-bit data type with 16 levels, each level covers exactly 1/16 = 6.25% of the probability mass.
2. The quantization levels are the midpoints (or expected values) within each bin. For example, the level representing the bin [Q(0/16), Q(1/16)] is the expected value of a standard normal truncated to that interval.
3. To quantize a weight tensor: normalize the block to zero mean and unit variance (per block of 64 weights), then map each normalized weight to the nearest NF4 level.

The resulting NF4 code has these properties:

- Levels are denser near zero (where most weights live) and sparser in the tails.
- For weights drawn from N(0, sigma), NF4 minimizes the expected quantization error across all possible 4-bit data types [DETTMERS-2023].
- Compared to fp4 (4-bit floating point), NF4 reduces quantization error by ~20% for normally-distributed weights.

### NF4 vs. fp4 vs. int4

| Data type | Level spacing | Best for | Quantization error (normal weights) |
|-----------|--------------|----------|--------------------------------------|
| int4      | Uniform      | Uniform distributions | High (wastes bits on tails) |
| fp4       | Log-scale    | Heavy-tailed distributions | Medium |
| NF4       | Normal quantiles | Normal distributions | Lowest |

Neural network weights are approximately normal, so NF4 wins. The gap is most pronounced for deeper layers where the weight distribution is tightest around zero.

## Double quantization: detailed mechanics

First-level quantization produces one fp32 scale factor per block of 64 weights. For a 7B model, that is 7B/64 = ~109M scale factors, each 4 bytes = ~437MB of overhead. This overhead partially negates the memory savings from 4-bit quantization.

Double quantization compresses these scale factors:

1. Group the fp32 scale factors into blocks of 256.
2. Quantize each block of 256 scale factors to 8-bit (fp8) using absmax quantization, producing one additional fp32 scale-of-scales per 256 block.

Memory accounting per parameter:

| Component | Bits per param |
|-----------|---------------|
| NF4 weight | 4.0 |
| First-level scale (fp32, per 64 weights) | 32/64 = 0.5 |
| **Without double quant: total** | **4.5** |
| Second-level scale factor (fp8, per 64 weights) | 8/64 = 0.125 |
| Scale-of-scales (fp32, per 256 x 64 weights) | 32/16384 ≈ 0.002 |
| **With double quant: total** | **4.127** |

Savings: 4.5 - 4.127 = 0.373 bits per parameter. For a 7B model: 7B x 0.373 / 8 = ~326MB. Not transformative on its own, but it is free — double quantization adds negligible compute overhead.

## Dequantization during the training forward pass

During training, NF4 weights must be dequantized to bf16 for every forward pass computation. The dequantization path:

```
For each weight block (64 weights):
    1. Load the fp8 scale factor for this block
    2. Dequantize the fp8 scale to fp32 using the scale-of-scales
    3. Load the 64 NF4 weight indices (4 bits each, packed into 32 bytes)
    4. Look up each NF4 index in the NF4 codebook to get the normalized value
    5. Multiply by the dequantized scale factor to get the bf16 weight
    6. Use the bf16 weight in the matmul
```

This dequantization happens on every forward pass. It is not cached between steps because caching the full bf16 weights would defeat the purpose of quantization. The compute overhead is approximately 5-10% compared to a bf16 forward pass, dominated by the memory bandwidth of loading and unpacking 4-bit values.

### Backward pass behavior

Gradients flow through the dequantized bf16 weights as if they were normal bf16 parameters, but the gradients are not applied to the base model weights. Only the LoRA adapter matrices A and B receive gradient updates. The frozen 4-bit base model is treated as a fixed function during backpropagation. This means:

- The 4-bit quantization error in the base weights is a constant bias, not a source of gradient noise.
- The LoRA adapter learns to compensate for quantization artifacts in the base model, in addition to learning the target task.
- This compensation explains part of the quality gap between QLoRA and bf16 LoRA: the adapter spends some of its capacity on "fixing" quantization errors instead of purely learning the task.

## Memory breakdown across model sizes

| Model | bf16 full FT | bf16 LoRA (r=16) | QLoRA (r=16) | QLoRA (r=32) |
|-------|-------------|-------------------|---------------|---------------|
| **1.5B (Qwen2.5-1.5B)** | | | | |
| Base model | 3.0GB | 3.0GB | 1.0GB | 1.0GB |
| Trainable params | 3.0GB (grads) + 9.0GB (Adam) | 0.01GB + 0.04GB | 0.01GB + 0.04GB | 0.02GB + 0.08GB |
| Activations (bs=4, seq=2048) | 2.0GB | 2.0GB | 2.0GB | 2.0GB |
| **Total** | **~17GB** | **~5.5GB** | **~3.5GB** | **~3.6GB** |
| **Fits on** | A100 40GB | RTX 3060 12GB | RTX 3060 12GB | RTX 3060 12GB |
| **7B (Llama-3.1-8B)** | | | | |
| Base model | 16.0GB | 16.0GB | 4.5GB | 4.5GB |
| Trainable params | 16.0GB + 48.0GB | 0.03GB + 0.13GB | 0.03GB + 0.13GB | 0.07GB + 0.26GB |
| Activations (bs=4, seq=2048) | 8.0GB | 4.0GB | 3.0GB | 3.0GB |
| **Total** | **~88GB** | **~20GB** | **~9.2GB** | **~9.5GB** |
| **Fits on** | 2x A100 80GB | RTX 4090 24GB | T4 16GB | T4 16GB |
| **13B (Llama-2-13B)** | | | | |
| Base model | 26.0GB | 26.0GB | 7.3GB | 7.3GB |
| Trainable params | 26.0GB + 78.0GB | 0.05GB + 0.21GB | 0.05GB + 0.21GB | 0.11GB + 0.42GB |
| Activations (bs=2, seq=2048) | 6.0GB | 4.0GB | 3.5GB | 3.5GB |
| **Total** | **~136GB** | **~30GB** | **~12.5GB** | **~13GB** |
| **Fits on** | 4x A100 | A100 40GB | RTX 4090 24GB | RTX 4090 24GB |
| **70B (Llama-3.1-70B)** | | | | |
| Base model | 140.0GB | 140.0GB | 38.5GB | 38.5GB |
| Trainable params | 140.0GB + 420.0GB | 0.26GB + 1.0GB | 0.26GB + 1.0GB | 0.53GB + 2.0GB |
| Activations (bs=1, seq=2048) | 12.0GB | 8.0GB | 6.0GB | 6.0GB |
| **Total** | **~712GB** | **~149GB** | **~47GB** | **~48.5GB** |
| **Fits on** | 16x A100 | 2x A100 80GB | 1x A100 80GB | 1x A100 80GB |

Key insight: QLoRA makes 70B model fine-tuning possible on a single A100. Without QLoRA, 70B models require multi-GPU setups even for LoRA.

## QLoRA vs. GPTQ and AWQ for training

GPTQ [FRANTAR-2023-GPTQ] and AWQ [LIN-2024-AWQ] are post-training quantization methods designed for inference. They can also be used as frozen base models for LoRA training, but there are important differences.

| Property | QLoRA (bitsandbytes NF4) | GPTQ 4-bit | AWQ 4-bit |
|----------|--------------------------|------------|-----------|
| Quantization method | Per-block absmax with NF4 codebook | Layer-wise optimal rounding (calibration data) | Activation-aware weight quantization |
| Calibration data required | No | Yes (128-1024 samples) | Yes (128-1024 samples) |
| Dequantization during training | Block-wise, on-the-fly | Kernel-fused, optimized for throughput | Kernel-fused, optimized for throughput |
| Training throughput | Baseline | 10-20% faster (better kernels) | 10-20% faster (better kernels) |
| Quantization quality | Good for training | Better for inference | Best for inference |
| Double quantization | Yes | No | No |
| Gradient flow | Through dequant path (correct) | Through dequant path (correct) | Through dequant path (correct) |
| Framework support | bitsandbytes + PEFT | AutoGPTQ + PEFT | AutoAWQ + PEFT |

In practice, GPTQ and AWQ produce slightly lower quantization error than NF4 because they use calibration data to minimize reconstruction loss. However, for training purposes, NF4 is the standard choice because: (1) no calibration step needed, (2) double quantization saves memory, and (3) bitsandbytes integration with PEFT is mature and well-tested.

If you already have a GPTQ or AWQ quantized model, you can train LoRA adapters on top of it using PEFT. The adapter quality is comparable to QLoRA. The main advantage is faster training throughput from optimized dequantization kernels.

## QLoRA on different hardware tiers

### T1: Consumer GPU (RTX 3090/4090, 24GB or T4 16GB)

This is QLoRA's primary target. Constraints and recommendations:

- **7B models:** batch_size=2-4, gradient_accumulation_steps=8-16, seq_len=2048. Training time: ~2 hours for 100k examples.
- **13B models:** batch_size=1-2, gradient_accumulation=16-32, seq_len=1024-2048. Training time: ~5 hours for 100k examples. Tight on T4; comfortable on RTX 4090.
- **70B models:** Does not fit on T1. Even QLoRA needs ~47GB.

Practical tips for T1:

```python
# Maximize T4/RTX 4090 utilization
training_args = SFTConfig(
    per_device_train_batch_size=2,     # Keep low
    gradient_accumulation_steps=16,     # Simulate larger batch
    gradient_checkpointing=True,        # Trade compute for memory
    max_seq_length=2048,                # Reduce if OOM
    optim="paged_adamw_8bit",           # 8-bit Adam saves optimizer memory
    bf16=True,                          # bf16 on Ampere+; fp16 on T4
)
```

Note: The T4 does not natively support bf16. On T4, use `fp16=True` instead and set `bnb_4bit_compute_dtype=torch.float16`. Watch for NaN losses — if they appear, reduce learning rate or add gradient clipping.

### T2: Single high-end GPU (A100 40-80GB, H100 80GB)

On T2 hardware, QLoRA's memory savings let you either:

1. **Train larger models:** 70B with QLoRA fits on 1x A100 80GB.
2. **Use larger batch sizes on 7B:** batch_size=8-16, seq_len=4096. Faster convergence.
3. **Run bf16 LoRA instead:** If the model fits in bf16, prefer bf16 LoRA over QLoRA for the small quality benefit. Use QLoRA only when bf16 LoRA does not fit.

### T3: Multi-GPU (2-8x A100/H100)

At T3, QLoRA is less critical because bf16 LoRA fits comfortably with model parallelism. However, QLoRA still has a use case: training 70B+ models on a single node without the complexity of FSDP or DeepSpeed. Load the 4-bit model with `device_map="auto"` across GPUs, attach LoRA adapters, and train. This avoids sharding configuration entirely.

```python
# Multi-GPU QLoRA without FSDP
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",  # Spreads layers across available GPUs
)
```

The downside: `device_map="auto"` uses naive pipeline parallelism, which has lower GPU utilization than FSDP. For maximum throughput on multi-GPU, use bf16 LoRA with FSDP instead.

## Additional failure modes

5. **Block size mismatch across checkpoints.** bitsandbytes uses a default block size of 64 weights for quantization. If you save a QLoRA checkpoint and load it with a different block size configuration, the scale factors will be misaligned and the model will produce garbage output. Always save and load with the same BitsAndBytesConfig.

6. **Mixed-precision confusion in multi-GPU setups.** When using `device_map="auto"` with QLoRA, different layers may land on different GPUs. If one GPU is an older architecture (e.g., V100) mixed with newer GPUs (A100), bf16 compute may silently fall back to fp32 on the V100, causing memory overflows. Use homogeneous GPU setups for QLoRA training.

7. **Adapter and base model version skew.** The adapter checkpoint stores the base model architecture metadata. If you update the base model version (e.g., from Llama-3.1-8B to Llama-3.1-8B-v2) but try to load an old adapter, the layer names or dimensions may mismatch. Always record the exact base model commit hash in your training logs.

8. **Checkpoint merge on CPU OOM.** Merging a QLoRA adapter requires dequantizing the full model to bf16 in memory. For a 70B model, this needs ~140GB of RAM. If your machine has less RAM, the merge will fail or swap to disk and take hours. Run merges on machines with sufficient CPU memory, or use a streaming merge implementation.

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
