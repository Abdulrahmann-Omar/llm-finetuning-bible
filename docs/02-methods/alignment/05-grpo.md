---
status: polished
last_reviewed: 2026-05-20
verified_citations: 8/8
minimum_hardware: T2
typical_runtime: "6-12 h on 1x A100 80GB for 7B / math tasks"
tier: T1
id: M4
---

# GRPO: Group Relative Policy Optimization

**Category:** Alignment / RL for Reasoning
**First proposed:** 2024, [SHAO-2024-GRPO] (in DeepSeekMath)
**Production-readiness:** Emerging (proven by DeepSeek-R1)

## TL;DR

GRPO is a reinforcement learning method that trains LLMs to reason by sampling multiple responses to each prompt, scoring them with a verifiable reward (e.g., binary math correctness), and optimizing the policy relative to the group mean. Unlike PPO, GRPO needs no critic/value model — the group of samples serves as its own baseline. This cuts memory by ~50% and eliminates value function instability. DeepSeek-R1 [DEEPSEEK-2025-R1] demonstrated that GRPO on verifiable tasks produces emergent chain-of-thought reasoning, making it the 2025 RL watershed for LLM fine-tuning.

## Mechanism

### The PPO problem GRPO solves

PPO for LLMs [SCHULMAN-2017] requires four models in memory simultaneously:
1. **Policy model** (the LLM being trained)
2. **Reference model** (frozen copy for KL penalty)
3. **Reward model** (scores outputs)
4. **Value model** (estimates expected future reward)

The value model is both expensive (same size as the policy) and unstable (value estimation errors compound across long sequences). GRPO eliminates it.

### GRPO's core idea

For each prompt x, sample G responses {y_1, ..., y_G} from the current policy. Score each with reward function r(x, y_i). Use the group statistics as the baseline:

```
Advantage(y_i) = (r(x, y_i) - mean(r(x, y_1..G))) / std(r(x, y_1..G))
```

Then optimize with a clipped policy gradient (like PPO) using these advantages:

```
L_GRPO = -E[min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)] + beta * KL(pi || pi_ref)
```

Where:
- `ratio = pi(y|x) / pi_old(y|x)` (importance weight)
- `A` is the group-relative advantage
- `eps` is the clipping parameter (typically 0.2)
- `beta` is the KL penalty weight

### Why group-relative works

The group of samples provides a natural baseline. If all G responses to a prompt are correct, the advantage is ~0 and the model doesn't update much. If some are correct and others wrong, the correct ones get positive advantage and the wrong ones negative. This is self-normalizing and doesn't require a learned value function.

### The R1 discovery: emergent chain-of-thought

[DEEPSEEK-2025-R1] showed that training a base model with GRPO on math and code tasks (with binary correctness reward) produces emergent chain-of-thought reasoning without any demonstration of reasoning in the training data. The model learns to "think" in order to get correct answers, because longer reasoning traces correlate with higher correctness rates.

This was the key insight: you don't need to teach the format of reasoning. You need to reward correct answers, and reasoning emerges as a strategy to achieve them.

## Minimum hardware tier

**T2** (1x A100 80GB) minimum for 7B models.

Memory breakdown for Llama-3.1-8B GRPO (bf16):

| Component | Memory |
|-----------|--------|
| Policy model (bf16) | ~16GB |
| Reference model (bf16) | ~16GB |
| No value model | 0GB (GRPO advantage!) |
| Sampling buffer (G=8 samples) | ~8GB |
| Optimizer states (LoRA) | ~2GB |
| **Total (LoRA-GRPO)** | **~42GB** |

Compare to PPO: would need an additional ~16GB for the value model, totaling ~58GB.

With QLoRA: policy and reference in 4-bit, ~20GB total. Fits on T1, but generation throughput is limited.

## Reproducible example

- Lab: [`labs/07-grpo-r1-style/`](../../../labs/07-grpo-r1-style/)

```python
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "meta-llama/Llama-3.1-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(model_id)

peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

def reward_fn(completions, prompts):
    """Binary correctness reward for math."""
    rewards = []
    for completion, prompt in zip(completions, prompts):
        # Extract answer, check against ground truth
        correct = check_math_answer(completion, prompt)
        rewards.append(1.0 if correct else 0.0)
    return rewards

training_args = GRPOConfig(
    output_dir="./grpo-output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    num_generations=8,          # G: samples per prompt
    max_completion_length=1024,
    max_prompt_length=512,
    beta=0.04,                  # KL penalty
    bf16=True,
    logging_steps=10,
)

trainer = GRPOTrainer(
    model=model,
    args=training_args,
    train_dataset=math_prompts,
    reward_funcs=reward_fn,
    peft_config=peft_config,
    tokenizer=tokenizer,
)

trainer.train()
```

## Hyperparameters that matter

| Param | Typical range | What it controls | Source |
|-------|--------------|------------------|--------|
| num_generations (G) | 4-16 | Samples per prompt; more = better baseline estimate | [SHAO-2024-GRPO] |
| beta | 0.01-0.1 | KL penalty; too low = divergence, too high = no learning | [SHAO-2024-GRPO] |
| lr | 1e-6 to 5e-5 | Lower than SFT; RL is sensitive | [DEEPSEEK-2025-R1] |
| clip_eps | 0.1-0.3 | PPO-style clipping; 0.2 is standard | [SCHULMAN-2017] |
| max_completion_length | 512-2048 | Max tokens generated per sample; longer for reasoning | Empirical |
| temperature | 0.7-1.0 | Sampling temperature for generation; higher = more exploration | Empirical |

### The num_generations trade-off

More samples per prompt (higher G) gives better advantage estimates but costs more generation time. G=8 is a practical default. G=4 works for binary rewards. G=16 gives diminishing returns for most tasks.

**Compute cost:** GRPO generates G completions per prompt per training step. At G=8, it generates 8x more tokens than SFT per step. This is the dominant cost — generation throughput determines training speed.

### The reward function

GRPO's power comes from the reward function design:

| Task type | Reward | Works well? |
|-----------|--------|-------------|
| Math (GSM8K, MATH) | Binary: correct answer = 1, wrong = 0 | Excellent |
| Code (HumanEval) | Binary: tests pass = 1, fail = 0 | Excellent |
| Structured extraction | Match score against schema | Good |
| Open-ended chat | LLM-as-judge score | Mediocre (reward hacking risk) |
| Creative writing | LLM-as-judge score | Poor (subjective, noisy) |

**Key insight:** GRPO works best when the reward is verifiable and binary. The R1 breakthrough happened on math and code, where correctness is unambiguous. Applying GRPO to open-ended tasks with subjective rewards often leads to reward hacking.

## The three-stage pipeline

The emerging production pattern:

```mermaid
graph LR
    BASE[Base Model] --> SFT[Stage 1: SFT<br/>Instruction following<br/>10k-100k examples]
    SFT --> DPO_STAGE[Stage 2: DPO<br/>Preference alignment<br/>30k-60k pairs]
    DPO_STAGE --> GRPO_STAGE[Stage 3: GRPO<br/>Reasoning on verifiable tasks<br/>Math/code prompts]
```

1. **SFT** teaches the model to follow instructions and produce coherent output.
2. **DPO** aligns the model to human/AI preferences (helpfulness, safety, style).
3. **GRPO** pushes reasoning capability on verifiable domains.

Each stage builds on the previous. Skipping SFT and going straight to GRPO from a base model can work [DEEPSEEK-2025-R1] but typically requires longer training.

## Known failure modes

1. **Reward hacking.** The model finds degenerate strategies that score well: copying the question, producing very long outputs (length bias), or exploiting reward function loopholes. Mitigation: use clean binary rewards, add format constraints, monitor generation samples during training.

2. **KL collapse.** If beta is too low, the policy diverges too far from the reference, producing incoherent or repetitive text. Mitigation: start with beta=0.04, increase if KL divergence exceeds 10-15 nats.

3. **Length bias.** Longer completions get more chances to reach the correct answer, so the model learns to be verbose. [DEEPSEEK-2025-R1] addressed this by including a format reward that penalizes excessive length. Mitigation: add a length penalty to the reward or cap max_completion_length.

4. **Training instability.** Policy gradient methods have high variance. Loss curves for GRPO are noisier than SFT or DPO. Mitigation: gradient accumulation (effective batch size 32+), learning rate warmup, gradient clipping.

5. **Generation bottleneck.** At G=8 with 7B model, each training step generates 8 x batch_size sequences. This is slow on single GPU. Mitigation: use vLLM as the generation backend (TRL supports this), or distribute generation across GPUs.

## GRPO vs PPO vs DPO

| Dimension | PPO | DPO | GRPO |
|-----------|-----|-----|------|
| Reward model needed | Yes | No (implicit) | External function |
| Value model needed | Yes | No | No |
| Data format | Prompts + reward scores | (prompt, chosen, rejected) | Prompts + reward function |
| Memory (7B, bf16) | ~58GB | ~40GB | ~42GB |
| Complexity | High (4 models) | Low (2 models) | Medium (2 models + sampling) |
| Best for | General alignment | Preference alignment | Verifiable reasoning |
| Training stability | Low (value function errors) | High | Medium |

## Cross-references

- DPO (preference alignment alternative): [M3](01-dpo.md)
- Three-stage pipeline: `docs/07-playbooks/multi-stage-sft-then-dpo-then-grpo.md`
- Process reward models: `docs/02-methods/reasoning/02-process-reward-models.md`
- R1-style training: `docs/02-methods/reasoning/01-r1-style.md`
- GRPO lab: `labs/07-grpo-r1-style/`

## Citations

[SHAO-2024-GRPO], [DEEPSEEK-2025-R1], [SCHULMAN-2017], [OUYANG-2022], [LIGHTMAN-2023], [ZELIKMAN-2022-STAR], [YUAN-2024-RFT], [HAVRILLA-2024]

---
Last reviewed: 2026-05-20.
