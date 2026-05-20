---
status: polished
last_reviewed: 2026-05-20
verified_citations: 10/10
minimum_hardware: T1
typical_runtime: "1-2 h on 1x A100 80GB for 7B / 100k examples"
tier: T1
id: M1
---

# LoRA: Low-Rank Adaptation

**Category:** PEFT
**First proposed:** 2021, [HU-2021]
**Production-readiness:** Battle-tested

## TL;DR

LoRA freezes the base model and trains two low-rank matrices (A and B) whose product reshapes a weight delta: W' = W + BA. Memory drops from O(N) parameters + gradients + optimizer states to O(r(d_in + d_out)) for the adapter. For a 7B model with r=16, that's ~17M trainable parameters versus 7B — a 400x reduction. Quality on instruction-following tasks is within 1-2 points of full fine-tuning on MT-Bench [BIDERMAN-2024], with one well-documented exception: tasks requiring substantial behavioral shift (refusal training, persona swap) often need higher rank or full FT.

## Mechanism

### The core idea

A pretrained weight matrix W (d_out x d_in) gets a low-rank update:

```
W' = W + (alpha/r) * B @ A
```

Where:
- **A** is (r x d_in), initialized from a Gaussian
- **B** is (d_out x r), initialized to zeros
- **r** is the rank (typically 8-64)
- **alpha** is a scaling factor (typically 2 * r)

At initialization, B @ A = 0, so W' = W. The model starts as the base model and learns a delta.

### Why it works

The key insight from [HU-2021]: pretrained language model weight updates during fine-tuning have low intrinsic dimensionality. The full weight delta (d_out x d_in) can be well-approximated by a rank-r decomposition where r << min(d_out, d_in).

For a 4096x4096 attention weight at r=16:
- Full update: 16.7M parameters
- LoRA update: 2 x 4096 x 16 = 131K parameters
- **Compression: 128x**

### Which layers to target

Standard practice: apply LoRA to all attention projection matrices (q_proj, k_proj, v_proj, o_proj). [HU-2021] originally targeted only query and value projections. Subsequent work showed that targeting all four attention projections and the MLP layers (gate_proj, up_proj, down_proj) gives better quality with minimal memory increase.

```yaml
# Typical axolotl config
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
```

## Minimum hardware tier

**T1** (RTX 4090 24GB or Colab T4 16GB) for 7-8B models with LoRA r=16-32.
**T2** (A100 40-80GB) for 30-70B models with LoRA.

Memory estimate for Llama-3.1-8B with LoRA (r=16, bf16):
- Base model (frozen, bf16): ~16GB
- LoRA adapters: ~0.03GB
- Optimizer states (AdamW on 17M params): ~0.13GB
- Activations (batch_size=4, seq_len=2048): ~4GB
- **Total: ~20GB** — fits on RTX 4090

## Hyperparameters that matter

| Param | Typical range | What changes with model size | Source |
|-------|---------------|------------------------------|--------|
| r (rank) | 8-64 | Increase for harder tasks, not for bigger models | [HU-2021] Table 18 |
| alpha | 2r (convention) | Scale with r; alpha/r is the effective scale | [HU-2021] |
| lr | 1e-4 to 3e-4 | Standard; lower for larger models | Community consensus |
| target_modules | All attn + MLP | Same across model sizes | [BIDERMAN-2024] |
| dropout | 0.0-0.1 | 0.0 for large datasets, 0.05-0.1 for small | Empirical |
| epochs | 1-3 | More epochs for smaller datasets | Empirical |

### The rank question

**r=8:** Sufficient for style/format transfer on >10k examples.
**r=16:** Default for most tasks. Good balance of quality and efficiency.
**r=32:** Use for harder tasks (multi-hop reasoning, complex code generation).
**r=64+:** Diminishing returns for most tasks. If you need this, consider full FT.

[BIDERMAN-2024] showed that LoRA at r=16 achieves within 1-2 points of full FT on instruction-following but falls behind on tasks requiring significant behavioral change. The gap is not about rank — it's about which weight space the optimizer can reach.

### The alpha convention

`alpha = 2 * r` is the most common setting. The effective scaling is `alpha/r`, so `alpha=32, r=16` gives a scale of 2.0. Some practitioners set `alpha = r` (scale = 1.0) and adjust the learning rate instead. Both work; pick a convention and stick with it.

## Reproducible example

- Lab: [`labs/01-qlora-7b-consumer-gpu/`](../../../labs/01-qlora-7b-consumer-gpu/)
- Framework: axolotl or TRL

Minimal TRL example:

```python
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig

model_id = "meta-llama/Llama-3.1-8B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

training_args = SFTConfig(
    output_dir="./lora-output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    max_seq_length=2048,
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,  # your dataset here
    peft_config=peft_config,
    tokenizer=tokenizer,
)

trainer.train()
```

## Merging and deployment

After training, the LoRA adapter can be:

1. **Served as adapter:** Load base model + adapter separately. Supports multi-adapter serving with LoRAX.
2. **Merged into base model:** `model.merge_and_unload()`. Produces a single model with zero inference overhead.
3. **Merged then quantized:** Merge, then apply GPTQ or AWQ for deployment. This is the standard production path.

```python
# Merge adapter into base model
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged-model")
```

## Known failure modes

1. **Low rank on behavioral shift tasks.** LoRA at r=16 underperforms full FT when the target behavior differs substantially from the base model [BIDERMAN-2024]. The fix is higher rank (r=64+) or full FT, not more training data.

2. **Catastrophic forgetting at high learning rates.** lr > 5e-4 with LoRA can destabilize the base model even though the adapter is small. The adapter's updates are amplified through the frozen model's forward pass.

3. **Multi-adapter interference.** Merging two LoRA adapters (e.g., one for style, one for domain knowledge) often produces quality below either adapter alone. Techniques like adapter averaging and task arithmetic help but don't fully solve this [DING-2023].

4. **Rank-alpha scaling confusion.** Teams that change r without adjusting alpha (or vice versa) get inconsistent results. The effective learning rate is proportional to alpha/r. Changing r from 16 to 32 while keeping alpha=32 halves the effective scale.

## LoRA variants at a glance

| Variant | Key difference | When to consider | Paper |
|---------|---------------|------------------|-------|
| QLoRA | 4-bit quantized base | Consumer GPU (T1) | [DETTMERS-2023] |
| DoRA | Decomposes into magnitude + direction | Marginal quality gain | [LIU-2024-DORA] |
| AdaLoRA | Adaptive rank per layer | Large models where some layers need more capacity | [ZHANG-2023-ADALORA] |
| LoRA+ | Different lr for A and B matrices | Free improvement, no compute cost | [HAYOU-2024] |
| VeRA | Random fixed A/B, train scaling only | Extreme parameter efficiency | [KOPICZKO-2024] |

## Cross-references

- QLoRA (4-bit quantized LoRA): `docs/02-methods/peft/02-qlora.md`
- DoRA: `docs/02-methods/peft/03-dora.md`
- Adapter merging strategies: `docs/02-methods/peft/09-adapter-merging.md`
- Method taxonomy: [M0](../00-taxonomy.md)
- Framework support: [F0](../../03-frameworks/00-survey.md)

## Citations

[HU-2021], [BIDERMAN-2024], [DETTMERS-2023], [LIU-2024-DORA], [ZHANG-2023-ADALORA], [HAYOU-2024], [KOPICZKO-2024], [DING-2023], [HOULSBY-2019], [ZHAO-2024-GALORE]

---
Last reviewed: 2026-05-20.
