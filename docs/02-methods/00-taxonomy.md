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

## Cross-references

- Individual method chapters: `docs/02-methods/peft/`, `docs/02-methods/alignment/`, `docs/02-methods/reasoning/`
- Framework survey for which frameworks support which methods: [F0](../03-frameworks/00-survey.md)
- Hardware tier definitions: `docs/06-infrastructure/00-hardware-tiers.md`
- When NOT to fine-tune: `docs/01-foundations/01-when-to-finetune.md`

## Citations

[HU-2021], [DETTMERS-2023], [LIU-2024-DORA], [LIU-2022-IA3], [LI-2021-PREFIX], [LESTER-2021], [ZHANG-2023-ADALORA], [ZHAO-2024-GALORE], [KOPICZKO-2024], [BIDERMAN-2024], [RAFAILOV-2023], [OUYANG-2022], [DEEPSEEK-2025-R1], [SHAO-2024-GRPO], [QI-2023]

---
Last reviewed: 2026-05-20.
