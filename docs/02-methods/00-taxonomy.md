---
status: polished
last_reviewed: 2026-05-20
verified_citations: 15/15
tier: T1
id: M0
---

# Method Taxonomy

**Estimated reading time:** 12 minutes

## TL;DR

Fine-tuning methods split into six families: full parameter updates, parameter-efficient adaptation (PEFT), preference alignment, reinforcement learning for reasoning, quantization-aware training, and domain-specific tuning (multimodal, tool-use, safety). Each family trades off memory, quality ceiling, and engineering complexity differently. This taxonomy maps every method in the repository to a family, a hardware tier, and a production-readiness level.

## The six families

```mermaid
graph TD
    FT[Fine-Tuning Methods] --> FULL[Full Parameter]
    FT --> PEFT[Parameter-Efficient]
    FT --> ALIGN[Preference Alignment]
    FT --> RL[RL for Reasoning]
    FT --> QUANT[Quantization-Aware]
    FT --> DOMAIN[Domain-Specific]

    FULL --> SFT[Vanilla SFT]
    FULL --> INST[Instruction Tuning]
    FULL --> CPT[Continued Pretraining]

    PEFT --> LORA[LoRA / QLoRA / DoRA]
    PEFT --> ADAPTERS[Adapters / IA3]
    PEFT --> PREFIX[Prefix / Prompt Tuning]
    PEFT --> LOWRANK[GaLore / VeRA]

    ALIGN --> DPO[DPO / IPO / SimPO]
    ALIGN --> RLHF[RLHF / PPO]
    ALIGN --> ORPO[ORPO / KTO]
    ALIGN --> RLAIF[RLAIF / CAI]

    RL --> GRPO[GRPO]
    RL --> PRM[Process Reward Models]
    RL --> STAR[STaR / RFT]

    QUANT --> PTQ[Post-Training: GPTQ / AWQ]
    QUANT --> QAT[QLoRA / bnb-4bit]

    DOMAIN --> VLM[VLM Tuning]
    DOMAIN --> TOOL[Tool-Use / Function Calling]
    DOMAIN --> SAFETY[Safety Tuning]
```

## Family 1: Full Parameter Fine-Tuning

Updates every weight in the model. Maximum quality ceiling; maximum cost.

| Method | Hardware | Typical Use | Key Paper |
|--------|----------|-------------|-----------|
| Vanilla SFT | T2-T4 | Domain adaptation, format learning | [WEI-2022-FLAN] |
| Instruction Tuning | T2-T4 | Teaching instruction-following | [CHUNG-2022-FLAN-T5] |
| Continued Pretraining | T3-T4 | Domain knowledge injection | [GUPTA-2023] |

**When to use full FT over PEFT:** When the target behavior differs substantially from the base model's capabilities. [BIDERMAN-2024] showed that LoRA learns less and forgets less than full FT — which is a feature when you want to preserve base capabilities, and a limitation when you need deep behavioral change.

**Failure modes:** (1) Catastrophic forgetting of base capabilities. (2) Overfitting on small datasets (<10k examples). (3) GPU memory — a 7B model needs ~56GB for full FT in bf16 with AdamW (params + gradients + optimizer states).

## Family 2: Parameter-Efficient Fine-Tuning (PEFT)

Freezes most of the base model. Trains a small number of additional or modified parameters.

| Method | Trainable Params (7B, typical) | Hardware | Quality vs Full FT | Key Paper |
|--------|-------------------------------|----------|--------------------|----|
| LoRA (r=16) | ~17M (0.24%) | T1-T2 | Within 1-2 pts on MT-Bench [BIDERMAN-2024] | [HU-2021] |
| QLoRA | ~17M + 4-bit base | T1 | Within 1-3 pts | [DETTMERS-2023] |
| DoRA | ~17M + magnitude | T1-T2 | Marginal gain over LoRA | [LIU-2024-DORA] |
| IA3 | ~0.5M | T1 | Below LoRA on complex tasks | [LIU-2022-IA3] |
| Prefix-Tuning | ~1M | T1 | Good for generation, weak for classification | [LI-2021-PREFIX] |
| Prompt Tuning | ~100K | T0-T1 | Only viable at >10B scale | [LESTER-2021] |
| AdaLoRA | ~17M (adaptive) | T1-T2 | Rank allocation improves efficiency | [ZHANG-2023-ADALORA] |
| GaLore | Depends on projection | T1-T2 | Memory savings in optimizer | [ZHAO-2024-GALORE] |
| VeRA | ~0.1M | T1 | Very low param count, limited expressiveness | [KOPICZKO-2024] |

**The LoRA dominance:** As of 2025, LoRA and QLoRA account for >80% of production fine-tuning workflows. The alternatives solve real problems (IA3 for extreme parameter efficiency, GaLore for optimizer memory), but LoRA's combination of simplicity, ecosystem support, and quality makes it the default.

**Failure modes:** (1) Low rank insufficient for tasks requiring deep behavioral change. (2) Merging multiple LoRA adapters degrades quality without careful weighting. (3) Rank too high wastes memory with no quality gain.

## Family 3: Preference Alignment

Teaches the model which outputs are preferred by humans or AI judges. Usually a second stage after SFT.

| Method | Requires Reference Model | Data Format | Key Paper |
|--------|------------------------|-------------|-----------|
| DPO | Yes | (chosen, rejected) pairs | [RAFAILOV-2023] |
| IPO | Yes | (chosen, rejected) pairs | [AZAR-2024-IPO] |
| SimPO | No | (chosen, rejected) pairs | [MENG-2024-SIMPO] |
| ORPO | No | (chosen, rejected) pairs | [HONG-2024-ORPO] |
| KTO | No | Binary (good/bad) per example | [ETHAYARAJH-2024] |
| RLHF/PPO | Yes (reward model) | Reward scores | [OUYANG-2022] |
| RLAIF | Yes (AI feedback) | AI-generated preferences | [LEE-2023-RLAIF] |
| Constitutional AI | Yes (AI feedback) | Principle-based revision | [BAI-2022-CONSTITUTIONAL] |

**The post-RLHF shift:** DPO [RAFAILOV-2023] made alignment accessible by eliminating the reward model training loop. ORPO [HONG-2024-ORPO] and SimPO [MENG-2024-SIMPO] further simplified by removing the reference model. KTO [ETHAYARAJH-2024] drops the pairing requirement entirely. The trend is toward lower engineering complexity at slight quality cost.

**Failure modes:** (1) DPO reward hacking — the model learns to produce outputs that pattern-match preferences without genuine quality improvement. (2) KL divergence collapse when beta is too low. (3) Data quality dominates method choice — bad preference pairs break all methods equally.

## Family 4: RL for Reasoning

Uses reinforcement learning to teach chain-of-thought reasoning. The 2025 watershed driven by DeepSeek-R1 [DEEPSEEK-2025-R1].

| Method | Key Idea | Key Paper |
|--------|----------|-----------|
| GRPO | Group-relative policy optimization; no critic model | [SHAO-2024-GRPO] |
| Process Reward Models | Reward each reasoning step, not just final answer | [LIGHTMAN-2023] |
| STaR | Bootstrap reasoning traces from correct answers | [ZELIKMAN-2022-STAR] |
| Rejection Sampling FT | Sample many, train on correct | [YUAN-2024-RFT] |

**The R1 template:** GRPO on verifiable tasks (math, code) with binary correctness reward. No human labels. The model learns to produce long chain-of-thought reasoning as an emergent behavior [DEEPSEEK-2025-R1].

**Failure modes:** (1) Reward hacking — model finds shortcuts that score well but don't generalize. (2) Length bias — model learns that longer outputs score higher. (3) Training instability — KL divergence and policy gradient variance require careful tuning.

## Family 5: Quantization-Aware Training

Reduces precision during training or inference. Critical enabler for consumer-GPU fine-tuning.

| Method | Precision | When Applied | Key Paper |
|--------|-----------|--------------|-----------|
| QLoRA (bnb-4bit) | 4-bit NormalFloat | During training | [DETTMERS-2023] |
| GPTQ | 4-bit | Post-training | [FRANTAR-2023-GPTQ] |
| AWQ | 4-bit (activation-aware) | Post-training | [LIN-2024-AWQ] |
| AQLM | 2-bit additive | Post-training | [EGIAZARIAN-2024-AQLM] |

**The quantization pipeline:** Train with QLoRA on 4-bit base -> merge adapter -> quantize merged model with GPTQ/AWQ for deployment. This is the standard production path for consumer GPU workflows.

## Family 6: Domain-Specific Tuning

Specialized fine-tuning for specific capabilities.

- **VLM Tuning:** Teaching vision-language models on image-text pairs. LLaVA-style architecture where a projection layer maps vision embeddings into language model space.
- **Tool-Use / Function Calling:** Teaching models to generate structured function calls. Data format is (instruction, tool_schema, expected_call).
- **Safety Tuning:** Maintaining or restoring safety alignment after fine-tuning. Critical because SFT and PEFT can degrade safety [QI-2023].

## Method selection decision tree

```mermaid
graph TD
    START[What do you need?] --> Q1{Substantial behavior change?}
    Q1 -->|Yes| Q2{Budget for T3+ hardware?}
    Q2 -->|Yes| FULL_FT[Full Fine-Tuning]
    Q2 -->|No| QLORA_HIGH[QLoRA with high rank r=64+]

    Q1 -->|No| Q3{Alignment / preference?}
    Q3 -->|Yes| Q4{Have paired preference data?}
    Q4 -->|Yes| DPO_PATH[DPO or SimPO]
    Q4 -->|No, binary| KTO_PATH[KTO]

    Q3 -->|No| Q5{Reasoning improvement?}
    Q5 -->|Yes| Q6{Verifiable tasks?}
    Q6 -->|Yes| GRPO_PATH[GRPO with binary reward]
    Q6 -->|No| PRM_PATH[Process Reward Model]

    Q5 -->|No| Q7{Consumer GPU only?}
    Q7 -->|Yes| QLORA_PATH[QLoRA r=16-32]
    Q7 -->|No| LORA_PATH[LoRA on A100+]
```

## Deeper method family descriptions

### Full parameter fine-tuning: what actually happens

In full parameter fine-tuning, every weight matrix in the model receives gradient updates. For a 7B parameter model using AdamW, this means the optimizer maintains two additional copies of every parameter (first and second moment estimates). The memory breakdown:

| Component | Size (7B model, bf16) | Notes |
|-----------|----------------------|-------|
| Model parameters | 14 GB | 7B params x 2 bytes (bf16) |
| Gradients | 14 GB | Same size as parameters |
| Optimizer states (AdamW) | 28 GB | 2 states x 14 GB each (fp32) |
| Activations (batch=1, seq=2048) | ~2-6 GB | Depends on architecture, increases with batch size |
| **Total minimum** | **~58-62 GB** | Before activation checkpointing |

With gradient checkpointing enabled, activation memory drops significantly (trading ~30% more compute for ~60% less activation memory), bringing the total to roughly 42-48 GB for a 7B model. This is why full fine-tuning of a 7B model fits on a single 80GB A100 but not on a 48GB A6000 without additional tricks.

**Continued pretraining vs instruction tuning:** These are both full FT but differ in data format and objective. Continued pretraining uses raw text with a standard next-token prediction loss — the model sees domain text and learns domain vocabulary, phrasing, and implicit knowledge. Instruction tuning uses (instruction, response) pairs and masks the loss on the instruction tokens so the model only learns to generate responses. Continued pretraining is a prerequisite when the domain is far from the base model's training distribution (medical, legal, non-English languages with low representation). Instruction tuning assumes the model already has the knowledge and just needs to learn to follow instructions.

**The continued pretraining recipe:** (1) Collect 1M-100M tokens of domain text. (2) Train with a learning rate 10-50x lower than pretraining (1e-5 to 5e-5 for a 7B model). (3) Use a short warmup (2-5% of steps) and cosine decay. (4) Monitor perplexity on a held-out domain set AND a general benchmark (HellaSwag, ARC) to detect forgetting. (5) Follow with instruction tuning on domain-specific (instruction, response) pairs.

### Parameter-efficient methods: beyond LoRA

LoRA dominates, but understanding the alternatives clarifies when LoRA is not enough.

**IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations):** Instead of adding low-rank matrices, IA3 learns three vectors that rescale the key, value, and feedforward activations. Total trainable parameters for a 7B model: ~500K (vs 17M for LoRA r=16). IA3 trains faster per step but converges to lower quality on tasks requiring significant behavioral change. Use IA3 when you have extreme memory constraints or very simple adaptation tasks (e.g., adjusting output verbosity).

**Prefix tuning:** Prepends learnable "virtual tokens" to the key and value matrices at each layer. These virtual tokens act like a persistent prompt that the model conditions on, but they are continuous vectors in embedding space rather than discrete tokens. Prefix tuning works well for generation tasks (summarization, translation) but underperforms LoRA on classification and complex reasoning. The key advantage: prefix parameters are completely independent of the base model, so you can swap prefixes without reloading the model — useful for multi-tenant serving.

**GaLore (Gradient Low-Rank Projection):** Instead of adding low-rank adapter matrices, GaLore projects the gradients themselves into a low-rank subspace during training. This reduces optimizer memory (the optimizer states are maintained in the projected space, not the full parameter space) while still updating all parameters. GaLore is not a PEFT method in the traditional sense — it updates every weight, but does so memory-efficiently. Use GaLore when you want full-FT quality with PEFT-level memory.

**DoRA (Weight-Decomposed Low-Rank Adaptation):** Decomposes each weight matrix into a magnitude component and a direction component, then applies LoRA only to the direction component. The magnitude is trained separately as a learnable vector. This decomposition more closely mimics how full fine-tuning updates weights (empirically, full FT changes direction more than magnitude). DoRA shows consistent 0.5-1.5 point gains over LoRA on instruction-following benchmarks, at negligible additional parameter cost. Use DoRA as a drop-in replacement for LoRA when every quality point matters and your framework supports it (TRL, axolotl both support DoRA).

### Preference alignment: engineering considerations

**Data format matters more than method choice.** DPO, IPO, SimPO, and ORPO all require (chosen, rejected) pairs. The quality of these pairs has more impact on final model quality than the choice between methods. A common pipeline:

1. Generate N responses per prompt from your SFT model (N=4-8).
2. Score each response with a reward model or human annotators.
3. Pair the highest-scoring with the lowest-scoring response for each prompt.
4. Filter out pairs where the score gap is too small (<0.5 on a 5-point scale) — ambiguous pairs hurt training.

**KTO data collection is cheaper.** KTO needs only binary labels (good/bad) per response, not pairs. This means your annotators make a single judgment per example instead of comparing two. Annotation throughput roughly doubles. KTO quality is typically 1-3 points below DPO on standard benchmarks, but the cheaper data collection can let you train on 2-3x more data, which may close the gap.

**Reference model cost.** DPO and IPO require computing log-probabilities under both the training model and a frozen reference model (usually the SFT checkpoint). This doubles GPU memory during training. SimPO and ORPO eliminate the reference model, halving alignment training memory. For a 7B model with LoRA, DPO needs ~24GB (model + reference + adapters), while SimPO needs ~16GB.

## Training cost estimates per method

Costs are approximate, based on cloud GPU pricing (A100 80GB at $2/hr, H100 at $3.50/hr, RTX 4090 at $0.40/hr) and typical training configurations. Assumes 7B parameter model, 10,000 training examples, 3 epochs, sequence length 2048.

| Method | GPU | Time | Cloud Cost | Notes |
|--------|-----|------|-----------|-------|
| QLoRA (r=16) | 1x RTX 4090 | 2-4 hrs | $0.80-1.60 | Cheapest path |
| QLoRA (r=16) | 1x A100 80GB | 1-2 hrs | $2-4 | Faster, same quality |
| LoRA (r=16, bf16) | 1x A100 80GB | 1-2 hrs | $2-4 | Slightly faster than QLoRA |
| LoRA (r=64, bf16) | 1x A100 80GB | 1.5-3 hrs | $3-6 | Higher quality ceiling |
| Full SFT (bf16) | 2x A100 80GB (FSDP) | 3-6 hrs | $12-24 | Minimum for 7B full FT |
| Full SFT (bf16) | 4x A100 80GB (FSDP) | 1.5-3 hrs | $12-24 | Same cost, faster wall clock |
| Continued pretrain (1M tokens) | 4x A100 80GB | 4-8 hrs | $16-32 | Before SFT stage |
| DPO (LoRA) | 1x A100 80GB | 2-4 hrs | $4-8 | Needs reference model in memory |
| DPO (LoRA) + SFT stage | 1x A100 80GB | 4-8 hrs total | $8-16 | Two-stage pipeline |
| SimPO (LoRA) | 1x RTX 4090 | 3-5 hrs | $1.20-2.00 | No reference model |
| GRPO (LoRA) | 2x A100 80GB | 6-12 hrs | $24-48 | Rollout generation is expensive |
| KTO (LoRA) | 1x A100 80GB | 2-3 hrs | $4-6 | Similar to DPO |

For 70B models, multiply GPU count by 8-10x and time by 2-3x. A full SFT of a 70B model on 10k examples typically requires 8x A100s for 12-24 hours ($200-400).

## Method selection decision tree with hardware constraints

```mermaid
graph TD
    START[Select fine-tuning method] --> HW{What hardware do you have?}

    HW -->|Single consumer GPU<br/>RTX 3090/4090, 24GB| CONSUMER_PATH
    HW -->|Single datacenter GPU<br/>A100/H100, 40-80GB| SINGLE_DC
    HW -->|Multi-GPU cluster<br/>2-8 GPUs| MULTI_PATH
    HW -->|Large cluster<br/>8+ GPUs| LARGE_PATH

    CONSUMER_PATH{What is your goal?}
    CONSUMER_PATH -->|Style/format change| QLORA_CONS[QLoRA r=16-32<br/>~6-10 GB VRAM]
    CONSUMER_PATH -->|Alignment| SIMPO_CONS[QLoRA SFT then SimPO<br/>No reference model needed<br/>~10-14 GB VRAM]
    CONSUMER_PATH -->|Capability improvement| QLORA_HIGH_CONS[QLoRA r=64<br/>All linear layers<br/>~12-16 GB VRAM]

    SINGLE_DC{What is your goal?}
    SINGLE_DC -->|Style/format change| LORA_DC[LoRA r=16-32, bf16<br/>~20-25 GB VRAM]
    SINGLE_DC -->|Alignment| DPO_DC[LoRA SFT then DPO<br/>~40-50 GB VRAM<br/>Fits on A100 80GB]
    SINGLE_DC -->|Deep behavior change| FULL_DC[Full SFT with<br/>gradient checkpointing<br/>~48-60 GB VRAM]

    MULTI_PATH{What is your goal?}
    MULTI_PATH -->|Maximum quality| FULL_MULTI[Full SFT with FSDP<br/>Then DPO stage]
    MULTI_PATH -->|Reasoning| GRPO_MULTI[SFT then GRPO<br/>Needs rollout GPUs]
    MULTI_PATH -->|Domain injection| CPT_MULTI[Continued pretrain<br/>Then SFT]

    LARGE_PATH -->|Any| FULL_LARGE[Full SFT on large models<br/>70B+ with ZeRO-3<br/>or tensor parallelism]
```

### Quick reference: method by VRAM budget

| Available VRAM | Model Size | Best Method | Expected Quality |
|---------------|------------|-------------|------------------|
| 8 GB | 3B | QLoRA r=8 | Good for simple tasks |
| 16 GB | 7B | QLoRA r=16 | Production-viable for most tasks |
| 24 GB | 7B | QLoRA r=32-64 | Strong quality, all linear layers |
| 24 GB | 13B | QLoRA r=16 | Larger model, moderate adaptation |
| 40 GB (A100 40GB) | 7B | LoRA r=32 bf16 | Near full-FT quality |
| 80 GB (A100 80GB) | 7B | Full SFT | Quality ceiling |
| 80 GB (A100 80GB) | 13B | LoRA r=64 bf16 | Strong quality |
| 80 GB (A100 80GB) | 70B | QLoRA r=16 | Viable but tight |
| 2x 80 GB | 70B | LoRA r=32 with FSDP | Production-grade |
| 8x 80 GB | 70B | Full SFT with FSDP/ZeRO-3 | Quality ceiling |

## Cross-references

- Individual method chapters: `docs/02-methods/peft/`, `docs/02-methods/alignment/`, `docs/02-methods/reasoning/`
- Framework survey for which frameworks support which methods: [F0](../03-frameworks/00-survey.md)
- Hardware tier definitions: `docs/06-infrastructure/00-hardware-tiers.md`
- When NOT to fine-tune: `docs/01-foundations/01-when-to-finetune.md`

## Citations

[HU-2021], [DETTMERS-2023], [LIU-2024-DORA], [LIU-2022-IA3], [LI-2021-PREFIX], [LESTER-2021], [ZHANG-2023-ADALORA], [ZHAO-2024-GALORE], [KOPICZKO-2024], [BIDERMAN-2024], [RAFAILOV-2023], [OUYANG-2022], [DEEPSEEK-2025-R1], [SHAO-2024-GRPO], [QI-2023]

---
Last reviewed: 2026-05-20.
