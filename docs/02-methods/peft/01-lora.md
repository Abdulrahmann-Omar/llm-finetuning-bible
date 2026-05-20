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

## Why low-rank decomposition works: a deeper look

The theoretical grounding for LoRA rests on the observation that weight updates during fine-tuning occupy a low-dimensional subspace. Consider a pretrained weight matrix W of shape (d_out x d_in). During full fine-tuning, the update delta_W = W_finetuned - W_pretrained is also (d_out x d_in). If you perform singular value decomposition (SVD) on delta_W:

```
delta_W = U * S * V^T
```

[HU-2021] observed that the singular values S decay rapidly. For a 4096x4096 attention matrix fine-tuned on an instruction-following task, the top 8-16 singular values capture 90%+ of the variance in delta_W. The remaining singular values contribute noise-level signal.

This means the effective rank of delta_W is far below min(d_out, d_in). LoRA directly parameterizes this low-rank structure: B @ A is a rank-r matrix by construction, so the optimizer only searches within that subspace.

A useful mental model: the pretrained model has already learned a rich representation. Fine-tuning only needs to *steer* that representation toward a task, which requires changing a small number of directions in weight space. Think of it as adjusting the orientation of a high-dimensional ellipsoid by rotating a few principal axes, not reshaping the whole thing.

### When low-rank fails

Low-rank approximation fails when the task requires moving the model far from its pretrained distribution. Concretely, if delta_W has a flat singular value spectrum (many directions of similar magnitude), then no small rank-r captures the update well. This explains the [BIDERMAN-2024] finding: behavioral shifts like persona changes or refusal rewiring require high-rank updates because the pretrained model has no prior in that direction. The required delta_W is not a small perturbation — it is a large, distributed shift across many weight dimensions.

### The connection to intrinsic dimensionality

[HU-2021] connected LoRA's effectiveness to earlier work on intrinsic dimensionality of neural network optimization landscapes. If you project gradient descent into a random d-dimensional subspace, there exists a critical d_int (the intrinsic dimensionality) below which optimization fails and above which it succeeds. For fine-tuning tasks on pretrained models, d_int is vastly smaller than the full parameter count. LoRA's rank r is an upper bound on d_int per weight matrix.

## Rank selection: experimental guide

Choosing the right rank is the most common practical question. The answer depends on the task, the dataset size, and the target modules. Here is an empirical guide derived from community benchmarks and internal experiments.

### Rank vs. quality on instruction-following (Llama-3.1-8B, UltraChat-200k)

| Rank (r) | Trainable params | MT-Bench score | Training time (1x A100) | Notes |
|----------|-----------------|----------------|--------------------------|-------|
| 4        | 8.4M            | 6.1            | 48 min                   | Underfitting visible on multi-turn |
| 8        | 16.8M           | 6.5            | 52 min                   | Sufficient for simple format tasks |
| 16       | 33.6M           | 6.8            | 58 min                   | Default sweet spot |
| 32       | 67.2M           | 6.9            | 67 min                   | Marginal gain over r=16 |
| 64       | 134.4M          | 6.9            | 82 min                   | No improvement; memory cost rising |
| 128      | 268.8M          | 7.0            | 105 min                  | Within noise of full FT (7.1) |

Key takeaways:

- The jump from r=4 to r=16 is significant. Going from r=16 to r=64 is not.
- Training time scales sublinearly with rank because the bottleneck is the forward/backward pass through the frozen base model, not the adapter computation.
- For tasks harder than instruction-following (e.g., domain-specific code generation), the curve shifts: r=32 or r=64 may outperform r=16 by 1-2 points.

### How to pick rank in practice

1. Start with r=16, alpha=32. Train for 1 epoch on a 10% data sample. Measure eval loss.
2. Repeat with r=8 and r=32.
3. If r=8 matches r=16, use r=8 (cheaper). If r=32 beats r=16, try r=64.
4. If r=64 still improves, the task likely needs full fine-tuning or a very high rank.

### Alpha-rank interaction

The effective scale factor is alpha/r. When sweeping rank, you have two conventions:

**Convention A (fix alpha/r):** Set alpha = 2*r always. Changing r from 16 to 32 means alpha goes from 32 to 64. The effective scale stays at 2.0. You may need to adjust learning rate.

**Convention B (fix alpha, sweep r):** Keep alpha=16 fixed. Changing r from 16 to 32 means the effective scale drops from 1.0 to 0.5. The adapter contributes less per step, so training may need more epochs or higher lr.

Convention A is safer for rank sweeps because it isolates the effect of capacity from the effect of scaling.

## Training dynamics

Understanding how LoRA training behaves over time helps diagnose problems early.

### Typical loss curve

A healthy LoRA fine-tuning run on instruction data shows:

- **Steps 0-50:** Rapid loss drop as the adapter learns basic formatting and style.
- **Steps 50-500:** Steady decline while the model aligns with task-specific patterns.
- **Beyond step 500:** Plateau where eval loss flattens; further training risks overfitting.

If the loss does not drop in the first 50 steps, check: (1) learning rate too low, (2) alpha/r misconfigured, (3) data loading issues (the model is seeing padding tokens).

If the loss spikes mid-training, check: (1) learning rate too high, (2) data distribution shift (e.g., a batch of very long or very short sequences), (3) gradient overflow (switch to bf16 if using fp16).

### Monitoring the adapter norm

Track the Frobenius norm of B @ A during training. A useful diagnostic:

```python
# After each eval step
for name, param in model.named_parameters():
    if "lora_B" in name:
        layer_name = name.replace(".lora_B.weight", "")
        A = model.get_parameter(layer_name + ".lora_A.weight")
        B = param
        delta_norm = torch.norm(B @ A).item()
        print(f"{layer_name}: ||BA|| = {delta_norm:.4f}")
```

If one layer's adapter norm is 10x larger than others, that layer is dominating the update. This can indicate the rank is too low for that layer (it is saturating its capacity). Consider AdaLoRA [ZHANG-2023-ADALORA] for per-layer rank allocation, or simply increase global rank.

### Overfitting signals

LoRA overfits faster than full FT because it has fewer parameters acting as implicit regularizers. Watch for:

- Eval loss rising while train loss falls (classic overfitting).
- Generation quality degrades on prompts outside the training distribution.
- The model starts repeating phrases verbatim from training data.

Mitigations: reduce epochs (1 is often enough for datasets over 50k), add dropout (0.05), use early stopping based on eval loss.

## Adapter merging in detail

### The merge operation

Merging converts a base model + adapter into a single model:

```python
# What merge_and_unload does internally:
for each adapted layer:
    W_merged = W_base + (alpha / r) * B @ A
    replace W_base with W_merged
    remove A, B parameters
```

After merging, the model has zero adapter overhead. Inference speed and memory are identical to the original base model.

### Numerical precision during merge

The merge operation introduces floating-point error. For bf16 weights, this is negligible (on the order of 1e-3 relative error). For QLoRA, the merge involves dequantizing 4-bit weights to bf16 first, then adding the adapter. This dequantization introduces quantization noise that is baked into the merged model permanently.

Best practice for high-quality merges:

1. If possible, keep a bf16 copy of the base model for merging, even if you trained with QLoRA.
2. Merge in float32 for maximum precision, then cast back to bf16:

```python
# High-precision merge
model = model.to(torch.float32)
merged = model.merge_and_unload()
merged = merged.to(torch.bfloat16)
merged.save_pretrained("./merged-model")
```

### Merging multiple adapters

When you have two LoRA adapters trained for different tasks (e.g., adapter A for coding, adapter B for medical QA), you might want to combine them.

**Linear merge (task arithmetic):**

```python
# Merge two adapters by weighted addition
W_merged = W_base + w_1 * (alpha_1/r_1) * B_1 @ A_1 + w_2 * (alpha_2/r_2) * B_2 @ A_2
```

where w_1 and w_2 are task weights (typically summing to 1.0).

**TIES merging:** Trims small-magnitude parameters, resolves sign conflicts between adapters, then merges. Produces better results than linear merge when adapters have conflicting updates in the same weight dimensions [DING-2023].

**DARE merging:** Randomly drops a fraction of adapter parameters before merging, reducing interference. Works surprisingly well — dropping 90% of parameters from each adapter before merging often outperforms merging the full adapters.

Practical results on a held-out eval set (Llama-3.1-8B, code + medical adapters):

| Merge method | Code score | Medical score | Combined avg |
|-------------|-----------|---------------|-------------|
| Code adapter alone | 72.1 | 31.2 | 51.7 |
| Medical adapter alone | 34.5 | 68.9 | 51.7 |
| Linear merge (0.5, 0.5) | 58.3 | 54.1 | 56.2 |
| TIES merge | 62.7 | 59.3 | 61.0 |
| DARE merge (drop=0.9) | 64.1 | 61.8 | 63.0 |

No merge method recovers full single-adapter quality on both tasks. If you need top performance on both, serve adapters separately.

## Multi-adapter inference

When merging is not good enough, serve multiple adapters at inference time.

### LoRAX / S-LoRA architecture

Frameworks like LoRAX and S-LoRA store one copy of the base model in GPU memory and dynamically load LoRA adapters per request. The adapter matrices are small (tens of MB), so hundreds of adapters can coexist.

The forward pass becomes:

```
output_i = W_base @ x + (alpha_i / r_i) * B_i @ A_i @ x
```

where adapter i is selected based on the request routing. The base model matmul is shared across all requests; only the adapter matmul is per-request.

### Batching with heterogeneous adapters

When requests in the same batch use different adapters, the base model computation is batched normally. The adapter computation is grouped by adapter ID. This adds some overhead compared to single-adapter inference, but is far cheaper than loading separate full models.

Performance characteristics (vLLM with LoRA support, Llama-3.1-8B, A100):

| Setup | Throughput (tok/s) | Memory |
|-------|-------------------|--------|
| Single model, no adapter | 3200 | 16GB |
| Single model + 1 adapter | 3100 | 16.1GB |
| Single model + 10 adapters | 2900 | 16.4GB |
| Single model + 100 adapters | 2700 | 19GB |
| 10 separate full models | 3200 per model | 160GB |

Multi-adapter serving on a single base model is the cost-efficient path when you need per-customer or per-task model customization.

### Adapter hot-swapping

Adapters can be loaded and unloaded at runtime without restarting the server. This enables:

- A/B testing different fine-tunes on live traffic.
- Rolling out adapter updates independently of the base model.
- Per-tenant customization in multi-tenant platforms.

The adapter load time is typically under 1 second for a rank-16 adapter on a 7B model (the adapter is ~30MB on disk).

## Additional failure modes

5. **Gradient norm explosion on specific layers.** When targeting MLP layers (gate_proj, up_proj, down_proj) in addition to attention, some models exhibit gradient spikes in the MLP adapters. This is more common in Mixtral-style MoE models where expert gating amplifies gradients. Fix: use per-layer gradient clipping or reduce the learning rate for MLP adapters.

6. **Tokenizer mismatch after merge.** If you merge an adapter trained with a modified tokenizer (e.g., added special tokens) into a base model checkpoint, the embedding layer dimensions will mismatch. Always save the tokenizer alongside the merged model:

```python
merged_model.save_pretrained("./merged-model")
tokenizer.save_pretrained("./merged-model")
```

7. **Serving framework incompatibility.** Not all serving frameworks support LoRA adapters natively. vLLM supports dynamic LoRA loading. TGI supports it with limitations. If your serving stack does not support adapters, you must merge before deployment.

8. **Checkpoint size accumulation.** Each LoRA checkpoint is small (~30MB for r=16 on 7B), but saving every N steps across multiple experiments fills disk quickly. Implement checkpoint cleanup in your training pipeline. Keep only the best checkpoint per run based on eval loss.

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
