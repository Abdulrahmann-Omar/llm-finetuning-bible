# Voice Sample: Andrej Karpathy — nanoGPT README

**Source:** https://github.com/karpathy/nanoGPT/blob/master/README.md
**Fetched:** 2026-05-20

## Key voice traits

1. **Imperative, runs-as-typed.** Every code block is a complete command you paste and run.
2. **Casual but precise.** "lol" next to actual loss numbers. Humor doesn't undermine technical content.
3. **Hardware-aware.** Separate sections for GPU, CPU, Apple Silicon — never assumes one platform.
4. **Concrete numbers.** "~300-line boilerplate training loop", "3 minutes", "loss of 1.4697".
5. **No adjective inflation.** "simplest, fastest" backed by line counts and timings, not claims.
6. **Acknowledges limits.** "I didn't really tune the hyperparameters", "feel free to try!".

## Representative excerpt

> The simplest, fastest repository for training/finetuning medium-sized GPTs.
> It is a rewrite of minGPT that prioritizes teeth over education. Still under
> active development, but currently the file `train.py` reproduces GPT-2 (124M)
> on OpenWebText, running on a single 8XA100 40GB node in about 4 days of training.
> The code itself is plain and readable: `train.py` is a ~300-line boilerplate
> training loop and `model.py` a ~300-line GPT model definition, which can
> optionally load the GPT-2 weights from OpenAI. That's it.
