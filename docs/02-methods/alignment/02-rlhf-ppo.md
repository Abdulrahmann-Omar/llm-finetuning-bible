---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M4
---

# RLHF with PPO

**Estimated reading time:** 8 minutes

## TL;DR

RLHF (Reinforcement Learning from Human Feedback) with PPO (Proximal Policy Optimization) is the original alignment method used by InstructGPT and ChatGPT. It trains a separate reward model on human preferences, then optimizes the language model against that reward using PPO. DPO has largely replaced RLHF/PPO for most practitioners because it eliminates the reward model training step, but RLHF/PPO remains relevant when you need an explicit reward signal (e.g., for online learning or reward model reuse across multiple policies).

## Three-stage pipeline

```
Stage 1: SFT          Stage 2: Reward Model     Stage 3: PPO
┌──────────┐          ┌──────────────────┐      ┌─────────────────┐
│ Base LLM │──SFT──→  │ SFT model copy   │      │ Policy (SFT)    │
│          │          │      +            │      │ + RL optimization│
│          │          │ Human preferences │      │ against reward   │
│          │          │      ↓            │      │ model            │
│          │          │ Reward model      │      │                  │
└──────────┘          └──────────────────┘      └─────────────────┘
```

1. **SFT:** Fine-tune a base model on instruction-following data (standard supervised training).
2. **Reward model:** Train a classifier on human preference pairs (chosen vs rejected) to predict which response a human would prefer. The reward model outputs a scalar score.
3. **PPO:** Use the reward model as a scoring function. Generate responses from the policy, score them, and update the policy using PPO to maximize reward while staying close to the SFT model (KL penalty).

## Why PPO is hard

PPO training requires 4 models in memory simultaneously:

| Model | Purpose | Trainable? | Memory (8B, bf16) |
|-------|---------|------------|-------------------|
| Policy | Generates responses | Yes | ~16GB |
| Reference | KL divergence anchor | No (frozen) | ~16GB |
| Reward model | Scores responses | No (frozen) | ~16GB |
| Value head | Baseline for advantage | Yes | ~0.1GB |

Total: ~48GB+ for an 8B model in bf16. This is why PPO requires at least 2x A100 80GB or equivalent for 7-8B models.

**Memory reduction strategies:**

- Use QLoRA for the policy model
- Share the base model between policy and reference (disable/enable adapters)
- Use a smaller reward model (e.g., 1.5B reward model for 8B policy)
- DeepSpeed ZeRO-3 across multiple GPUs

## When to use RLHF/PPO vs DPO

| Criterion | RLHF/PPO | DPO |
|-----------|----------|-----|
| Memory | 4 models (~48GB for 8B) | 2 models (~32GB for 8B) |
| Complexity | High (reward model + PPO loop) | Low (single training loop) |
| Reward model reuse | Yes (train once, use many times) | No (implicit reward) |
| Online learning | Yes (generate + score in loop) | No (offline preferences only) |
| Stability | Fragile (reward hacking, mode collapse) | Stable |
| Quality ceiling | Higher (with good reward model) | Good (simpler optimization) |
| Iteration speed | Slow (generation + scoring per step) | Fast (standard training loop) |

**Use RLHF/PPO when:** You already have a reward model, need online data generation, or are operating at a scale where reward model investment pays off (100k+ preference pairs, multiple policy iterations).

**Use DPO when:** You have preference data and want alignment with minimal infrastructure. This is the default for most teams.

## TRL PPO example

```python
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

# Load policy with value head
model = AutoModelForCausalLMWithValueHead.from_pretrained("sft-model")

# Load reward model
reward_model = AutoModelForSequenceClassification.from_pretrained("reward-model")

ppo_config = PPOConfig(
    learning_rate=1e-5,
    batch_size=64,
    mini_batch_size=8,
    ppo_epochs=4,
    kl_penalty="kl",
    init_kl_coef=0.2,
)

ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=model,
    ref_model=None,  # Uses model's pretrained weights as reference
    tokenizer=tokenizer,
)

# Training loop
for batch in dataloader:
    # Generate responses
    response_tensors = ppo_trainer.generate(batch["input_ids"])

    # Score with reward model
    rewards = reward_model(response_tensors)

    # PPO step
    stats = ppo_trainer.step(batch["input_ids"], response_tensors, rewards)
```

## Common failure modes

1. **Reward hacking.** The policy finds sequences that score high on the reward model but are low quality to humans. Mitigation: KL penalty, reward model ensembles, periodic human evaluation.

2. **Mode collapse.** The policy converges to a single response style. Mitigation: entropy bonus, diverse prompts, temperature during generation.

3. **KL divergence explosion.** Policy diverges too far from the reference model. Mitigation: reduce learning rate, increase KL penalty coefficient, use adaptive KL controller.

4. **Reward model overoptimization.** As policy improves, the reward model becomes less accurate because it was trained on weaker policy outputs. Mitigation: iterative RLHF (retrain reward model periodically).

## Historical significance

RLHF/PPO was the alignment method for:

- InstructGPT [OUYANG-2022] — the paper that started instruction-following LLMs
- ChatGPT (initial release)
- Llama-2-Chat [TOUVRON-2023]

DPO [RAFAILOV-2023] simplified this pipeline by showing you could optimize preferences directly without a separate reward model. Most open-source alignment work now uses DPO or GRPO, but understanding RLHF/PPO remains important for understanding why these alternatives exist and when explicit reward models are still valuable.
