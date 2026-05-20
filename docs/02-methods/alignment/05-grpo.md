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

## Advantage computation in detail

The advantage function is the core mechanism that separates GRPO from standard policy gradient methods. Understanding the math and its edge cases is critical for debugging training runs.

### Full computation pipeline

For a prompt x and G sampled completions {y_1, ..., y_G}:

```
1. Score each completion: r_i = reward(x, y_i)  for i in 1..G
2. Compute group mean: mu = (1/G) * sum(r_i)
3. Compute group std:  sigma = sqrt((1/G) * sum((r_i - mu)^2))
4. Normalize:          A_i = (r_i - mu) / max(sigma, epsilon)
```

where epsilon (typically 1e-8) prevents division by zero when all rewards are identical.

### Edge case: all-correct or all-wrong groups

When all G samples for a prompt receive the same reward (e.g., all correct or all wrong on a math problem), sigma = 0 and all advantages are 0. The model receives no gradient signal from this prompt.

This is by design: if the model gets everything right, there is nothing to learn. If it gets everything wrong, there is no positive example to reinforce. However, this means:

- Easy prompts (where the model always succeeds) do not contribute to training. This is fine — training time is spent on prompts at the model's frontier.
- Very hard prompts (where the model never succeeds at the current capability level) also do not contribute. This can be a problem: if your dataset is too hard, the model may receive almost no signal.

Track the fraction of "zero-signal" prompts per batch. If it exceeds 70%, your dataset difficulty is mismatched with the model's capability. Either mix in easier prompts or warm up with SFT first.

### Per-token vs. per-sequence advantage

GRPO assigns a single advantage score to the entire completion. This means all tokens in a correct completion receive equal positive reinforcement, even tokens that were unhelpful or wrong but happened to precede the correct answer. This is a credit assignment limitation.

Process reward models (PRMs) [LIGHTMAN-2023] address this by providing per-step rewards, allowing per-token advantage estimation. However, PRMs are expensive to train and apply. In practice, per-sequence advantage with binary rewards works well for math and code tasks because the model learns which reasoning patterns lead to correct answers over many training steps.

### Advantage normalization: why it matters

Without normalization (subtracting mean and dividing by std), the policy gradient has high variance. A prompt where all completions score 0.9-1.0 would produce gradients of similar magnitude to a prompt where completions score 0.0-0.1, even though the second prompt has more to learn from.

Normalization ensures:
- The gradient magnitude is proportional to the quality *spread* within the group, not the absolute reward level.
- The policy focuses updates on prompts where the model's outputs vary in quality (the learning frontier).
- Training is stable across datasets with different reward scales (binary 0/1 vs. continuous 0-10).

## Reward function design patterns

The reward function is the most impactful design choice in GRPO. Unlike DPO (where the loss is self-contained), GRPO's learning signal comes entirely from the reward.

### Pattern 1: Binary correctness

```python
def binary_reward(completion, prompt, ground_truth):
    """1.0 if correct, 0.0 if wrong."""
    predicted = extract_answer(completion)
    return 1.0 if predicted == ground_truth else 0.0
```

Best for: math (GSM8K, MATH, competition math), code (pass/fail tests), factual QA with known answers.

Failure mode: the model learns to hedge. If partial credit is never awarded, the model may learn to output answers without showing work (shorter outputs are less likely to contain parsing errors). Fix: pair binary correctness with a format reward.

### Pattern 2: Format + correctness (R1-style)

```python
def r1_reward(completion, prompt, ground_truth):
    """Combined format and correctness reward."""
    reward = 0.0

    # Format check: must contain <think> and <answer> tags
    has_think = "<think>" in completion and "</think>" in completion
    has_answer = "<answer>" in completion and "</answer>" in completion

    if has_think and has_answer:
        reward += 0.2  # Format bonus

        # Correctness check: extract from <answer> tags
        answer = extract_between_tags(completion, "answer")
        if answer == ground_truth:
            reward += 0.8  # Correctness bonus

    return reward
```

This is the pattern [DEEPSEEK-2025-R1] used. The format reward teaches the model to structure its reasoning in a parseable way. The correctness reward teaches it to reason correctly. Separating format and correctness prevents the model from gaming the format check alone.

### Pattern 3: Multi-aspect scoring

```python
def multi_aspect_reward(completion, prompt, ground_truth):
    """Weighted sum of multiple reward components."""
    scores = {}

    # Correctness (primary signal)
    scores["correct"] = 1.0 if check_answer(completion, ground_truth) else 0.0

    # Format compliance
    scores["format"] = check_format(completion)  # 0.0 to 1.0

    # Length penalty (prevent verbose outputs)
    token_count = len(tokenizer.encode(completion))
    scores["brevity"] = max(0.0, 1.0 - token_count / 2048)

    # Weighted combination
    weights = {"correct": 0.7, "format": 0.2, "brevity": 0.1}
    return sum(weights[k] * scores[k] for k in scores)
```

Multi-aspect rewards give finer-grained signal but introduce reward design complexity. The weight ratios between components are hyperparameters that need tuning. Start with correctness-dominant weights (0.7+) and adjust based on training behavior.

### Pattern 4: LLM-as-judge reward

```python
def judge_reward(completion, prompt):
    """Use another LLM to score the completion."""
    judge_prompt = f"""Rate the following response from 0 to 10.
    Question: {prompt}
    Response: {completion}
    Score:"""
    score = call_judge_model(judge_prompt)
    return score / 10.0
```

This pattern is necessary for open-ended tasks (creative writing, general chat) where no verifiable ground truth exists. Drawbacks: expensive (each reward computation requires a forward pass of the judge model), noisy (LLM judges are inconsistent), and prone to reward hacking (the policy model learns to produce outputs that game the judge's biases).

If using LLM-as-judge rewards, take these precautions:
- Use a judge model at least as large as the policy model.
- Add randomization to the judge prompt to reduce exploitable patterns.
- Monitor generated samples manually every 100 steps to catch reward hacking early.

## Multi-reward composition

When multiple reward signals are available, you can combine them in several ways.

### Additive composition

```python
def combined_reward(completion, prompt, ground_truth):
    r_correct = binary_reward(completion, prompt, ground_truth)
    r_format = format_reward(completion)
    r_safety = safety_reward(completion)
    return 0.6 * r_correct + 0.2 * r_format + 0.2 * r_safety
```

Simple and predictable. The optimal behavior maximizes the weighted sum. Downside: a model that scores 0 on safety but 1.0 on correctness gets a reward of 0.6, which is still positive reinforcement. The model may learn to ignore safety.

### Multiplicative composition (gating)

```python
def gated_reward(completion, prompt, ground_truth):
    r_safety = safety_reward(completion)
    if r_safety < 0.5:
        return 0.0  # Safety gate: fail safety = zero reward
    r_correct = binary_reward(completion, prompt, ground_truth)
    r_format = format_reward(completion)
    return 0.7 * r_correct + 0.3 * r_format
```

Multiplicative gating ensures that a required property (safety, format compliance) must be satisfied before other rewards matter. This creates a strict hierarchy of priorities. The downside is sharper reward boundaries, which can slow learning in early training when the model rarely passes the gate.

### Reward shaping tips

- Keep the total reward in [0, 1]. GRPO's advantage normalization handles scale, but extreme reward ranges (e.g., [-100, 100]) can cause numerical issues in the loss computation.
- Avoid sparse rewards where most completions score 0. If fewer than 20% of completions in a batch receive positive reward, the gradient signal is too sparse for stable training. Mix in easier prompts or use a more gradual reward function.
- Log reward component distributions separately. If one component dominates (e.g., format reward is always 0.2 while correctness varies 0.0-1.0), the model will focus on the varying component and ignore the constant one.

## GRPO training dynamics

GRPO training dynamics differ substantially from SFT and DPO. Understanding these differences prevents misinterpreting normal training behavior as problems.

### Loss curve behavior

The GRPO loss curve is noisier than SFT because of the sampling variance. Each batch draws G completions per prompt, and the reward distribution varies across batches. Expect:

- **Steps 0-200:** Loss is volatile. The model explores broadly, many completions are wrong. The loss may not show a clear downward trend.
- **Steps 200-1000:** Loss begins a noisy descent as the model discovers strategies that produce correct answers more often.
- **Steps 1000-5000:** Loss descent slows. The model refines its strategies. Mean reward per batch increases steadily.
- **Steps 5000+:** Plateau. The model has learned most of what the current reward function can teach. Further training risks overfitting to specific answer patterns.

Do not use the loss value alone to judge training progress. Instead, track the mean reward per batch (should increase monotonically when averaged over 100-step windows) and the KL divergence from the reference (should increase slowly, not spike).

### Reward curve

The most informative metric is the mean reward across all generated completions per batch:

```python
# Log this in your training callback
mean_reward = np.mean(batch_rewards)
std_reward = np.std(batch_rewards)
frac_correct = np.mean([r > 0.5 for r in batch_rewards])
```

A healthy run on a math task typically shows:
- frac_correct starts at 10-30% (the base model's existing math capability).
- frac_correct rises to 40-70% over training.
- If frac_correct exceeds 80%, the dataset is too easy or the model is overfitting to specific problem types.

### KL divergence monitoring

The KL divergence between the policy and reference model should be tracked at every logging step. Healthy ranges:

| KL (nats) | Interpretation | Action |
|-----------|---------------|--------|
| 0-2       | Conservative update | Normal for early training |
| 2-10      | Moderate deviation | Normal for mid-training |
| 10-20     | Significant deviation | Monitor output quality closely |
| 20+       | Potential divergence | Increase beta or reduce lr |

If KL rises rapidly (doubling every 100 steps), the training is likely diverging. Stop and increase beta or reduce learning rate.

## Detailed comparison with PPO

### Architecture comparison

PPO for LLMs requires four models loaded simultaneously:

```
PPO memory layout:
  Policy model (trainable):     16GB (7B bf16)
  Reference model (frozen):     16GB
  Reward model (frozen):        16GB (separate model)
  Value model (trainable):      16GB (same arch as policy)
  Optimizer states (policy):    ~2GB (LoRA) / ~48GB (full)
  Optimizer states (value):     ~2GB (LoRA) / ~48GB (full)
  Total (LoRA):                 ~68GB
  Total (full FT):              ~160GB
```

GRPO eliminates the reward model (replaced by a function) and the value model (replaced by group statistics):

```
GRPO memory layout:
  Policy model (trainable):     16GB
  Reference model (frozen):     16GB
  No reward model:              0GB (function call)
  No value model:               0GB (group baseline)
  Sampling buffer:              ~8GB (G=8 completions)
  Optimizer states (LoRA):      ~2GB
  Total (LoRA):                 ~42GB
```

### Stability comparison

PPO's instability comes from two sources:

1. **Value function errors.** The value model estimates V(s) — the expected future reward from a given state (token position). For long sequences, this estimation is inaccurate because the future depends on many subsequent tokens. Value errors compound across the sequence, producing noisy advantage estimates.

2. **Reward model exploitation.** If the reward model is imperfect (and it always is), PPO exploits its weaknesses. The policy finds outputs that score high on the reward model without genuinely improving quality.

GRPO avoids both: no value model means no value estimation errors, and the reward function is typically deterministic (binary correctness), so there are no exploitable imperfections. However, GRPO has its own stability challenges:

- Higher gradient variance due to sampling (mitigated by larger G).
- Reward function design flaws are directly transmitted to the policy (no learned reward model to smooth over design mistakes).

### When PPO still wins

PPO is superior when:

- The reward is complex and cannot be expressed as a simple function (e.g., "be helpful and honest and harmless" — this requires a learned reward model).
- Per-token credit assignment matters (PPO's value function provides per-token advantages; GRPO assigns per-sequence advantages only).
- You need to combine multiple reward signals through a learned reward model rather than hand-designed composition.

## Practical R1-style recipes

### Recipe 1: Math reasoning (GSM8K-style)

Starting model: Llama-3.1-8B-Instruct (SFT already done)

```python
# Reward function
def math_reward(completions, prompts):
    rewards = []
    for completion, prompt in zip(completions, prompts):
        reward = 0.0
        # Format: expect <think>...</think>\n<answer>...</answer>
        if "<think>" in completion and "</think>" in completion:
            reward += 0.1
        if "<answer>" in completion and "</answer>" in completion:
            reward += 0.1
            answer = extract_between_tags(completion, "answer").strip()
            expected = get_ground_truth(prompt)
            if answer == expected:
                reward += 0.8
        rewards.append(reward)
    return rewards

# Training config
config = GRPOConfig(
    output_dir="./grpo-math",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=5e-6,
    num_generations=8,
    max_completion_length=1024,
    max_prompt_length=256,
    beta=0.04,
    bf16=True,
    temperature=0.8,
    logging_steps=10,
    save_steps=200,
    gradient_checkpointing=True,
)
```

Expected outcomes: GSM8K accuracy improves from ~60% (Instruct baseline) to ~75-80% after 2000 steps. The model learns to produce step-by-step reasoning within `<think>` tags.

### Recipe 2: Code generation (HumanEval-style)

```python
import subprocess

def code_reward(completions, prompts):
    rewards = []
    for completion, prompt in zip(completions, prompts):
        # Extract code block
        code = extract_code_block(completion)
        test_code = get_test_cases(prompt)

        # Run tests in sandbox
        try:
            result = subprocess.run(
                ["python", "-c", code + "\n" + test_code],
                timeout=10, capture_output=True
            )
            passed = result.returncode == 0
        except subprocess.TimeoutExpired:
            passed = False

        rewards.append(1.0 if passed else 0.0)
    return rewards
```

Code reward functions require sandboxing. Never execute untrusted code without a container or restricted execution environment. Use Docker containers, gVisor, or similar isolation for the test execution.

### Recipe 3: Multi-step from base model (R1-zero style)

[DEEPSEEK-2025-R1] showed that GRPO can train a base model (no SFT) to reason from scratch. This requires:

1. **Longer training:** 5-10x more steps than starting from an Instruct model.
2. **Lower learning rate:** 1e-6 to prevent catastrophic divergence from the base distribution.
3. **Curriculum:** Start with easy problems (1-step arithmetic) and gradually increase difficulty. Without curriculum, the model receives near-zero signal on hard problems.
4. **Patience:** Emergent reasoning appears after thousands of steps, not hundreds. The loss curve may appear flat for the first 500-1000 steps.

```python
# R1-zero style config
config = GRPOConfig(
    learning_rate=1e-6,        # Very low for base model
    num_train_epochs=10,       # Longer training
    num_generations=16,        # More samples for sparse signal
    max_completion_length=2048, # Reasoning chains can be long
    temperature=1.0,           # Maximum exploration
    beta=0.01,                 # Allow large deviation from base
)
```

This recipe is expensive. On a 7B model with G=16, expect 10-20 hours on 1x A100. On consumer GPUs, use QLoRA with G=4 and accept slower convergence.

## Additional failure modes

6. **Answer extraction failures.** If the reward function cannot reliably extract the answer from the model's output, correct completions get scored as wrong. This is the most common silent failure in GRPO. Test your extraction logic on 100+ model outputs before starting training. Use regex patterns that handle whitespace, newlines, and formatting variations.

7. **Temperature collapse.** During training, the model may converge to deterministic outputs (effectively temperature=0). When this happens, all G samples for a prompt become identical, advantages are all 0, and training stalls. Monitor the entropy of generated completions. If entropy drops below 1.0 nats, increase the sampling temperature or add an entropy bonus to the reward.

8. **Prompt contamination.** If the training prompts include examples from the evaluation set (e.g., GSM8K train and test overlap), the model will memorize answers rather than learn reasoning. Always decontaminate your training set against all evaluation benchmarks.

9. **Reward function latency.** For code execution rewards, each reward computation may take seconds (compiling and running code). With G=8 and batch_size=4, each training step requires 32 reward evaluations. Parallelize reward computation and set appropriate timeouts.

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
