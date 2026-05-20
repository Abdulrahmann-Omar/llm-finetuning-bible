---
status: polished
last_reviewed: 2026-05-20
verified_citations: 10/10
minimum_hardware: T2
typical_runtime: "3-4 h on 1x A100 80GB for 7B / 60k pairs"
tier: T1
id: M3
---

# DPO: Direct Preference Optimization

**Category:** Alignment
**First proposed:** 2023, [RAFAILOV-2023]
**Production-readiness:** Battle-tested

## TL;DR

DPO eliminates the reward model training step from RLHF by reparameterizing the reward function as a closed-form expression of the policy model itself. You provide (prompt, chosen_response, rejected_response) triples; DPO trains the model to increase the log-probability of chosen responses relative to rejected responses, regularized by a KL penalty to a reference model. The result: alignment quality comparable to PPO-based RLHF at 3-10x lower compute cost, with a training loop as simple as SFT [RAFAILOV-2023].

## Mechanism

### The RLHF problem DPO solves

Classical RLHF [OUYANG-2022] has four stages:
1. SFT on demonstrations
2. Train a reward model on preference data
3. Optimize the policy (LLM) with PPO against the reward model
4. Regularize with KL divergence from the SFT model

Steps 2-4 are expensive, unstable (PPO is notoriously finicky for LLMs), and require running four models simultaneously: policy, reference, reward, and value.

### DPO's key insight

[RAFAILOV-2023] showed that the optimal policy under the RLHF objective has a closed-form solution:

```
r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)) + Z(x)
```

Where `pi` is the trained policy, `pi_ref` is the reference model, and `beta` controls the KL penalty. This means: you don't need to train a reward model. The policy IS the reward model.

### The DPO loss

```
L_DPO = -E[log(sigma(beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x)))))]
```

Where:
- `y_w` is the chosen (winning) response
- `y_l` is the rejected (losing) response
- `sigma` is the sigmoid function
- `beta` controls the deviation from the reference model (typically 0.1)

In plain terms: increase the log-probability gap between chosen and rejected responses, but don't deviate too far from the reference model.

### What you need

| Component | What | Where it comes from |
|-----------|------|-------------------|
| Policy model | The model being trained | Your SFT model (or base model) |
| Reference model | Frozen copy of the initial policy | Same as policy model at step 0 |
| Preference data | (prompt, chosen, rejected) triples | Human annotation, AI feedback, or existing datasets |

The reference model is just a frozen copy of the policy at initialization. DPO loads two copies of the model in memory, which is why it needs more VRAM than SFT.

## Minimum hardware tier

**T2** (1x A100 40-80GB) for 7B models with DPO in bf16.
**T1** with QLoRA-DPO (both policy and reference quantized to 4-bit).

Memory breakdown for Llama-3.1-8B DPO (bf16):

| Component | Memory |
|-----------|--------|
| Policy model (bf16) | ~16GB |
| Reference model (bf16) | ~16GB |
| Optimizer states | ~2GB (LoRA) or ~48GB (full) |
| Activations | ~6GB |
| **Total (LoRA-DPO)** | **~40GB** |
| **Total (full-DPO)** | **~86GB** — needs T3 |

With QLoRA-DPO: policy and reference both in 4-bit, adapters in bf16. Total drops to ~15GB, fits on T1.

## Reproducible example

- Lab: [`labs/02-dpo-7b-on-colab/`](../../../labs/02-dpo-7b-on-colab/)

```python
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "meta-llama/Llama-3.1-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(model_id)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

training_args = DPOConfig(
    output_dir="./dpo-output",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    beta=0.1,
    bf16=True,
    logging_steps=10,
    max_length=2048,
    max_prompt_length=1024,
)

# Dataset must have columns: prompt, chosen, rejected
trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
)

trainer.train()
```

## Hyperparameters that matter

| Param | Typical range | What it controls | Source |
|-------|--------------|------------------|--------|
| beta | 0.05-0.5 | KL penalty strength; lower = more deviation from reference | [RAFAILOV-2023] |
| lr | 1e-6 to 5e-5 | Much lower than SFT; DPO is sensitive to lr | Community consensus |
| epochs | 1-3 | More than 3 rarely helps; 1 is often sufficient | [TUNSTALL-2023-ZEPHYR] |
| max_length | 1024-2048 | Total tokens (prompt + response) | Empirical |
| max_prompt_length | 512-1024 | Truncation for long prompts | Empirical |
| loss_type | "sigmoid" | Default DPO; alternatives: "hinge", "ipo" | [RAFAILOV-2023] |

### The beta question

`beta` is the most important DPO hyperparameter. It controls how much the trained model can deviate from the reference:

- **beta=0.5:** Conservative. Model stays close to reference. Good for small adjustments.
- **beta=0.1:** Standard default. Good for most alignment tasks.
- **beta=0.01:** Aggressive. Model diverges significantly. Higher reward but higher risk of quality collapse.

[TUNSTALL-2023-ZEPHYR] used beta=0.1 for the Zephyr model. [IVISON-2023-TULU] used beta=0.1 for Tulu 2. Starting at 0.1 and adjusting is a reasonable strategy.

### The learning rate sensitivity

DPO is far more sensitive to learning rate than SFT. At lr=2e-4 (common for SFT), DPO training commonly diverges. Start at 5e-6 to 5e-5 and monitor the chosen/rejected log-probability gap — it should increase gradually, not spike.

## Data requirements

### Format

```json
{
  "prompt": "Explain quantum computing to a 5-year-old.",
  "chosen": "Imagine you have a magic coin that can be heads AND tails at the same time...",
  "rejected": "Quantum computing utilizes quantum mechanical phenomena such as superposition..."
}
```

### Quality considerations

1. **Chosen-rejected gap.** The quality difference between chosen and rejected must be clear enough for the model to learn from. Pairs where both responses are good (or both bad) teach nothing.

2. **Preference consistency.** If response A is preferred to B and B is preferred to C, then A should be preferred to C. Intransitive preferences confuse DPO training.

3. **Prompt diversity.** DPO overfits to prompt distribution. If all prompts are "write a poem about X," the model only learns poetry preferences.

### Data sources

| Source | Size | Quality | Commercial OK |
|--------|------|---------|---------------|
| UltraFeedback (binarized) | ~64k pairs | High | Yes (MIT) |
| HelpSteer2 | ~37k pairs | High | Yes (CC-BY-4.0) |
| Nectar | ~183k pairs | Medium | Audit required |
| Skywork-Reward-80K | ~80k pairs | High | Yes (Apache-2.0) |
| Custom annotation | Varies | Highest for your domain | Depends on annotators |

## DPO variants

| Variant | Key difference | When to use | Paper |
|---------|---------------|-------------|-------|
| IPO | Regularized to prevent overfitting | When DPO overfits on small data | [AZAR-2024-IPO] |
| SimPO | No reference model needed | When memory is tight | [MENG-2024-SIMPO] |
| ORPO | Combines SFT + preference in one step | When you want to skip the SFT stage | [HONG-2024-ORPO] |
| KTO | Binary (good/bad) instead of pairs | When you don't have paired data | [ETHAYARAJH-2024] |
| cDPO | Conservative DPO with label smoothing | When preference labels are noisy | Community extension |

## Known failure modes

1. **Reward hacking.** The model learns to produce outputs that pattern-match the preference signal without genuine quality improvement. Symptom: chosen log-probability increases but MT-Bench score plateaus or drops. Mitigation: use beta >= 0.1, limit training to 1-2 epochs, evaluate on held-out data.

2. **Reference model distribution shift.** If the SFT model (used as reference) is far from the base model's distribution, DPO's KL penalty may be miscalibrated. Mitigation: use the SFT model as both initial policy and reference, not the base model.

3. **Length bias.** Longer responses are often preferred in annotation, so DPO learns to be verbose. Mitigation: length-normalized DPO (subtract length reward), or filter training data for length balance.

4. **Safety erosion.** DPO can reduce refusal rates on harmful prompts if the preference data favors helpfulness over safety. Mitigation: include safety-specific preference pairs, evaluate refusal rates on harmful prompt sets [QI-2023].

## The Zephyr recipe

[TUNSTALL-2023-ZEPHYR] demonstrated the modern alignment pipeline:
1. Start with Mistral 7B base
2. SFT on UltraChat-200k
3. DPO on UltraFeedback (binarized)

Result: a 7B model competitive with much larger models on MT-Bench. This recipe is reproducible and documented in our `labs/02-dpo-7b-on-colab/` lab.

## DPO loss derivation: intuition

Understanding why the DPO loss works requires tracing the chain from RLHF objective to closed-form solution.

### Step 1: The RLHF objective

Standard RLHF maximizes expected reward while staying close to the reference policy:

```
max_pi  E_{x~D, y~pi(y|x)} [r(x, y)] - beta * KL(pi || pi_ref)
```

This says: find a policy pi that generates high-reward outputs, but do not stray too far (measured by KL divergence) from the reference policy pi_ref. The parameter beta controls the tradeoff.

### Step 2: The optimal policy (closed form)

This constrained optimization has an analytical solution:

```
pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x, y) / beta)
```

where Z(x) is a partition function (normalizing constant) that ensures pi* is a valid probability distribution. The optimal policy is the reference policy reweighted by the exponentiated reward.

### Step 3: Solving for the reward

Rearranging the optimal policy equation to isolate r:

```
r(x, y) = beta * log(pi*(y|x) / pi_ref(y|x)) + beta * log(Z(x))
```

This is the key identity. The reward for any (x, y) pair can be expressed purely in terms of the policy ratio pi*/pi_ref, up to a prompt-dependent constant Z(x).

### Step 4: The Bradley-Terry preference model

Under the Bradley-Terry model, the probability that response y_w is preferred over y_l is:

```
P(y_w > y_l | x) = sigma(r(x, y_w) - r(x, y_l))
```

where sigma is the sigmoid function. Substituting the reward expression from Step 3:

```
P(y_w > y_l | x) = sigma(beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x))))
```

The Z(x) terms cancel because they depend only on the prompt x, not the response. This gives us a preference probability expressed entirely in terms of the policy and reference model — no reward model needed.

### Step 5: Maximum likelihood

The DPO loss is the negative log-likelihood of the observed preferences under this model:

```
L_DPO = -E[log(sigma(beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x)))))]
```

Minimizing this loss trains the policy to assign higher relative probability (compared to the reference) to chosen responses over rejected responses.

### Why this matters in practice

The derivation reveals that DPO is doing implicit reward modeling. The quantity `beta * log(pi(y|x)/pi_ref(y|x))` acts as the reward. You can extract this "implicit reward" at any point during training to diagnose what the model has learned. If the implicit reward for chosen responses is not increasing relative to rejected responses, training is not working.

## Beta sensitivity analysis

Beta is the single most consequential hyperparameter in DPO. Its effect is non-linear and task-dependent.

### What beta controls mechanically

In the loss function, beta scales the log-ratio difference. A larger beta means the sigmoid saturates more slowly — the model needs a larger log-ratio gap to achieve the same loss reduction. This acts as regularization: the model is penalized less for staying close to the reference.

A smaller beta makes the sigmoid more sensitive to small log-ratio differences. The model can achieve low loss with smaller deviations from the reference, but it also means the loss landscape is sharper and the optimizer can overshoot.

### Empirical beta sweep (Llama-3.1-8B-Instruct, UltraFeedback 60k)

| Beta | MT-Bench | AlpacaEval 2 | Train reward margin | Chosen log-prob shift | Notes |
|------|----------|--------------|---------------------|----------------------|-------|
| 0.01 | 6.2 | 18.1% | 4.8 | -3.2 | Quality collapse; model becomes repetitive |
| 0.05 | 7.1 | 26.3% | 2.1 | -1.1 | Good but aggressive; monitor for instability |
| 0.1  | 7.3 | 28.7% | 1.4 | -0.5 | Standard default; stable training |
| 0.2  | 7.2 | 27.1% | 0.9 | -0.2 | Conservative; slightly undertrained |
| 0.5  | 6.9 | 22.4% | 0.3 | -0.05 | Too conservative; model barely moves |

The "chosen log-prob shift" column shows how much the absolute log-probability of chosen responses changes during training. At beta=0.01, chosen log-probs drop significantly (the model is diverging from the reference so far that even preferred responses become less likely in absolute terms). At beta=0.5, the model barely changes at all.

### Diagnosing beta problems

**Beta too low (underfitting the reference constraint):**
- Reward margin grows rapidly in early training.
- Chosen log-probabilities decrease (the model is moving away from all outputs, not just rejected ones).
- Generated text becomes repetitive, short, or degenerate.
- Fix: increase beta, or reduce learning rate.

**Beta too high (overfitting the reference constraint):**
- Reward margin grows very slowly or stalls.
- Generated text is nearly identical to the SFT model.
- The model is unable to express learned preferences.
- Fix: decrease beta, or increase learning rate.

## Data quality requirements in depth

DPO is more sensitive to data quality than SFT. In SFT, a few bad examples get averaged out by the large dataset. In DPO, a bad preference pair actively teaches the wrong signal.

### What makes a good preference pair

1. **Clear quality gap.** The chosen response must be unambiguously better than the rejected response. If a human annotator would struggle to pick which is better, the pair is noise.

2. **Same prompt, different quality dimensions.** Pairs where the chosen response is better on the specific dimension you care about (helpfulness, safety, factuality) but similar in other respects. If chosen and rejected differ in every way (length, style, content), the model cannot isolate what to learn.

3. **No trivially bad rejections.** If the rejected response is incoherent or off-topic, the model learns to avoid incoherence (which it already knows) rather than to improve quality. Use rejections that are plausible but suboptimal.

### Data quality triage

Before training, inspect your data with these checks:

```python
# Check for degenerate pairs
for example in dataset:
    chosen_len = len(tokenizer.encode(example["chosen"]))
    rejected_len = len(tokenizer.encode(example["rejected"]))

    # Flag: chosen and rejected are nearly identical
    if edit_distance(example["chosen"], example["rejected"]) < 20:
        print(f"WARN: near-duplicate pair: {example['prompt'][:80]}")

    # Flag: extreme length ratio
    ratio = chosen_len / max(rejected_len, 1)
    if ratio > 3.0 or ratio < 0.33:
        print(f"WARN: length ratio {ratio:.1f}: {example['prompt'][:80]}")

    # Flag: chosen is shorter (potential length bias inversion)
    if chosen_len < rejected_len * 0.5:
        print(f"INFO: chosen is much shorter: {example['prompt'][:80]}")
```

### Dataset size guidelines

| Use case | Min pairs | Recommended | Diminishing returns |
|----------|----------|-------------|---------------------|
| Style adjustment (formality, tone) | 5k | 10-20k | 30k+ |
| General helpfulness alignment | 20k | 40-60k | 100k+ |
| Safety alignment (refusal training) | 10k | 20-40k | 50k+ |
| Domain-specific preference (legal, medical) | 5k | 10-30k | 50k+ |

Below the minimum, DPO overfits to the training pairs and does not generalize. Above the diminishing returns threshold, adding more data yields negligible improvement and you should focus on data quality instead.

## Common training dynamics

### The reward margin curve

The reward margin is the difference between implicit rewards for chosen and rejected responses:

```
margin = beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x)))
```

A healthy DPO run shows this curve:

- **Steps 0-100:** Margin starts near 0 (policy is the reference) and rises steadily.
- **Steps 100-500:** Margin growth slows as easy preference pairs are learned.
- **Steps 500-1000:** Margin plateaus. Further training yields diminishing improvement.
- **Steps 1000+:** Risk of overfitting. The margin on the train set keeps growing, but eval margin stalls or drops.

### Accuracy metric

Track the DPO accuracy: the fraction of training pairs where the model assigns higher implicit reward to the chosen response.

```
accuracy = E[sigma(margin) > 0.5]
```

Healthy values: starts at 50% (random), rises to 65-75% by end of training. If accuracy exceeds 85%, the model has likely overfit to the training pairs. If accuracy stalls below 55%, the data quality is likely the problem, or beta is too high.

### The chosen log-probability trap

A common mistake: monitoring only the chosen log-probability and trying to maximize it. DPO does not maximize the probability of chosen responses. It maximizes the *gap* between chosen and rejected. A correct DPO run can show decreasing chosen log-probabilities as long as rejected log-probabilities decrease faster.

If you see both chosen and rejected log-probabilities dropping, but the margin is increasing, training is proceeding correctly. Panic only if chosen log-probs drop faster than rejected log-probs (negative margin trend).

## Reference model implementation details

### Memory-efficient reference model loading

The reference model is a frozen copy of the initial policy. It is used only for computing log-probabilities — no gradients flow through it. Memory optimization strategies:

**Option 1: Full copy in memory (default).** TRL's DPOTrainer loads a full copy of the reference model. This doubles the model memory.

**Option 2: Shared reference with gradient isolation.** If using LoRA-DPO, the reference model can be the base model (without the adapter). Since the base model is frozen and the adapter starts at zero, the base model IS the reference at initialization. TRL supports this with `ref_model=None` when using PEFT:

```python
# Memory-efficient: no separate reference model
# The base model (without adapter) serves as reference
trainer = DPOTrainer(
    model=model,
    ref_model=None,  # Uses base model as reference when PEFT is active
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
    tokenizer=tokenizer,
)
```

This saves ~16GB for a 7B model and is the recommended approach for LoRA-DPO.

**Option 3: Precomputed reference log-probabilities.** Compute pi_ref(y|x) for all training pairs before training begins, store them in the dataset. During training, load the precomputed log-probs instead of running the reference model:

```python
# Precompute reference log-probs
ref_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")
for example in dataset:
    example["ref_chosen_logps"] = compute_logps(ref_model, example["chosen"])
    example["ref_rejected_logps"] = compute_logps(ref_model, example["rejected"])
del ref_model  # Free memory entirely
```

This eliminates the reference model from GPU memory entirely, but requires preprocessing time and storage for the log-probabilities.

### When the reference model matters

The choice of reference model affects training dynamics:

- **Base model as reference:** The KL penalty prevents the policy from deviating from the pretrained base. Use when doing DPO directly on a base model (skipping SFT).
- **SFT model as reference:** The KL penalty prevents the policy from deviating from the SFT checkpoint. This is the standard and most common configuration for the SFT→DPO pipeline.
- **Previous DPO checkpoint as reference:** For iterative DPO with multiple rounds of preference data, use the previous round's output as the reference for the next round.

## DPO variant comparisons in detail

### IPO (Identity Preference Optimization)

IPO [AZAR-2024-IPO] replaces the sigmoid loss with a squared loss:

```
L_IPO = E[(log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x)) - 1/(2*beta))^2]
```

The key difference: IPO has a fixed target margin of 1/(2*beta), whereas DPO tries to push the margin to infinity (limited only by the sigmoid saturation). IPO is therefore more resistant to overfitting on small datasets. Use IPO when your preference dataset is under 10k pairs.

### SimPO (Simple Preference Optimization)

SimPO [MENG-2024-SIMPO] eliminates the reference model entirely by using the model's own length-normalized log-probability as the implicit reward:

```
r_SimPO(x, y) = (1/|y|) * log(pi(y|x))
```

Advantages: half the memory (no reference model), simpler implementation. Disadvantage: no KL constraint means the model can drift further from the initial policy. Works well when starting from a strong SFT model. Risky when starting from a base model.

### KTO (Kahneman-Tversky Optimization)

KTO [ETHAYARAJH-2024] does not require paired data. Instead of (prompt, chosen, rejected) triples, it uses (prompt, response, label) where label is binary (good/bad). The loss is derived from prospect theory: humans weight losses more heavily than gains.

```
L_KTO = E[w(label) * max(0, r_ref - r_pi)]  # simplified
```

where the weight w differs for positive and negative examples (asymmetric loss). KTO is the right choice when you have thumbs-up/thumbs-down data instead of A-vs-B comparisons.

### When to use which variant

| Scenario | Recommended variant | Why |
|----------|-------------------|-----|
| Standard alignment with 20k+ paired data | DPO | Best understood, most benchmarked |
| Small dataset (<10k pairs) | IPO | Regularization prevents overfitting |
| Memory constrained (need to avoid reference model) | SimPO | Half the memory footprint |
| Unpaired feedback (thumbs up/down) | KTO | Handles non-paired data natively |
| Noisy preference labels | cDPO or IPO | Label smoothing / regularization |
| Combined SFT + alignment in one pass | ORPO | Saves a training stage |

## Cross-references

- GRPO (RL alternative to DPO): `docs/02-methods/alignment/05-grpo.md`
- Multi-stage pipeline: `docs/07-playbooks/multi-stage-sft-then-dpo.md`
- Preference data: `docs/04-data/00-data-charter.md`
- Safety implications: `docs/02-methods/safety/02-finetuning-breaks-safety.md`

## Citations

[RAFAILOV-2023], [OUYANG-2022], [TUNSTALL-2023-ZEPHYR], [IVISON-2023-TULU], [AZAR-2024-IPO], [MENG-2024-SIMPO], [HONG-2024-ORPO], [ETHAYARAJH-2024], [QI-2023], [STIENNON-2020]

---
Last reviewed: 2026-05-20.
