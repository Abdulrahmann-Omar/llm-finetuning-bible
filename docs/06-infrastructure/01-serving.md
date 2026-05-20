---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: I1
---

# Serving Fine-Tuned Models

**Estimated reading time:** 7 minutes

## TL;DR

After fine-tuning, you need to serve the model for inference. The main decision: serve the merged model (simpler) or serve the base + adapter (multi-tenant). vLLM is the default choice for GPU serving. llama.cpp covers CPU and Apple Silicon. For multi-adapter serving, use vLLM's LoRA support or LoRAX.

## Deployment pipeline

```
Training output             Serving format           Serving engine
┌──────────────┐           ┌──────────────┐         ┌─────────────┐
│ LoRA adapter │──merge──→ │ HF format    │──vLLM──→│ GPU server  │
│              │           │ (bf16/fp16)  │         │             │
│              │──merge──→ │ GGUF (q4_k_m)│──llama──→│ CPU/Mac     │
│              │           │              │  .cpp   │             │
│              │──direct─→ │ Base + adapter│──vLLM──→│ Multi-LoRA  │
└──────────────┘           └──────────────┘         └─────────────┘
```

## Step 1: Merge adapter (if needed)

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# Load base model in full precision for merge
base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    torch_dtype=torch.float32,  # Use fp32 for merge to avoid precision loss
)

# Load and merge adapter
model = PeftModel.from_pretrained(base, "path/to/adapter")
merged = model.merge_and_unload()

# Save merged model
merged.save_pretrained("merged_model")
tokenizer.save_pretrained("merged_model")
```

## Step 2: Quantize for serving (optional)

### GGUF for CPU/Mac serving

```bash
# Using llama.cpp's convert script
python convert_hf_to_gguf.py merged_model --outtype q4_k_m --outfile model.gguf

# Or using unsloth's built-in export
model.save_pretrained_gguf("model", tokenizer, quantization_method="q4_k_m")
```

### AWQ for GPU serving

```python
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_pretrained("merged_model")
model.quantize(tokenizer, quant_config={"w_bit": 4, "q_group_size": 128})
model.save_quantized("model_awq")
```

## Step 3: Serve

### vLLM (GPU, recommended)

```bash
# Serve merged model
vllm serve merged_model --dtype bfloat16 --max-model-len 4096

# Serve with LoRA adapters (no merge needed)
vllm serve meta-llama/Llama-3.1-8B \
    --enable-lora \
    --lora-modules adapter1=path/to/adapter1 adapter2=path/to/adapter2 \
    --max-loras 4
```

vLLM with multi-LoRA: load the base model once, serve multiple adapters. Each request specifies which adapter to use. VRAM overhead per adapter is minimal (~80MB for r=16 on 8B model).

### llama.cpp (CPU/Mac)

```bash
# Serve GGUF model
./llama-server -m model.gguf -c 4096 --port 8080

# With GPU offloading (if GPU available)
./llama-server -m model.gguf -c 4096 -ngl 35 --port 8080
```

### TGI (Hugging Face Text Generation Inference)

```bash
docker run --gpus all -p 8080:80 \
    ghcr.io/huggingface/text-generation-inference:latest \
    --model-id merged_model --dtype bfloat16
```

## Serving engine comparison

| Engine | GPU | CPU | Multi-LoRA | Throughput | Ease of setup |
|--------|-----|-----|------------|------------|---------------|
| vLLM | Yes | No | Yes | Highest | Medium |
| TGI | Yes | No | Yes | High | Easy (Docker) |
| llama.cpp | Optional | Yes | No | Medium | Easy |
| Ollama | Optional | Yes | No | Medium | Easiest |
| SGLang | Yes | No | Yes | Highest | Medium |

## Performance tips

1. **Use continuous batching** (vLLM, TGI do this by default). Increases throughput 5-10x over naive batching.
2. **Set `max-model-len`** to your actual maximum, not the model's context window. Lower values save KV-cache memory.
3. **AWQ > GPTQ for serving.** AWQ is faster at inference time on most GPUs.
4. **Profile before deploying.** Run a load test to find the right `--tensor-parallel-size` and `--max-num-seqs` for your hardware.
