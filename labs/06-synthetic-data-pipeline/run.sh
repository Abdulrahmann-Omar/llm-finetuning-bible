#!/bin/bash
# Lab 06: Synthetic Data Pipeline
# Usage: bash run.sh [--smoke]
# Requires: OPENAI_API_BASE and OPENAI_API_KEY env vars
set -euo pipefail

SEED=${SEED:-42}
SMOKE=${1:-""}

echo "=== Lab 06: Synthetic Data Pipeline ==="
echo "Seed: $SEED"

if [ "$SMOKE" = "--smoke" ]; then
    echo "[smoke] Checking dependencies..."
    python3 -c "import openai; import json; print('All imports OK')"
    python3 -c "import json; seeds = [json.loads(l) for l in open('seeds.jsonl')]; print(f'{len(seeds)} seed instructions loaded')"
    echo "[smoke] PASSED"
    exit 0
fi

OUTDIR="runs/${SEED}"
mkdir -p "$OUTDIR"

pip freeze > "$OUTDIR/env.txt"

echo "=== Generating synthetic data ==="
python3 -c "
import openai, json, os, hashlib, random

random.seed(int(os.environ.get('SEED', 42)))
outdir = os.environ.get('OUTDIR', 'runs/42')

# Load seeds
seeds = [json.loads(line) for line in open('seeds.jsonl')]
print(f'Loaded {len(seeds)} seed instructions')

client = openai.OpenAI()

generated = []
for i, seed in enumerate(seeds):
    print(f'Generating {i+1}/{len(seeds)}: {seed[\"instruction\"][:60]}...')
    try:
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': 'You are a helpful assistant. Provide clear, accurate, detailed responses.'},
                {'role': 'user', 'content': seed['instruction']}
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        generated.append({
            'instruction': seed['instruction'],
            'response': response.choices[0].message.content,
            'model': response.model,
            'seed_hash': hashlib.sha256(seed['instruction'].encode()).hexdigest()[:16],
        })
    except Exception as e:
        print(f'  ERROR: {e}')

# Save raw generations
with open(f'{outdir}/generated_raw.jsonl', 'w') as f:
    for item in generated:
        f.write(json.dumps(item) + '\n')
print(f'Generated {len(generated)} raw examples')

# Quality filtering
filtered = []
for item in generated:
    resp = item['response']
    # Filter: too short, too long, or empty
    if len(resp) < 50:
        print(f'  FILTERED (too short): {item[\"instruction\"][:40]}...')
        continue
    if len(resp) > 4000:
        print(f'  FILTERED (too long): {item[\"instruction\"][:40]}...')
        continue
    filtered.append(item)

# Dedup by instruction hash
seen = set()
deduped = []
for item in filtered:
    h = item['seed_hash']
    if h not in seen:
        seen.add(h)
        deduped.append(item)

# Format for SFT
sft_data = []
for item in deduped:
    sft_data.append({
        'messages': [
            {'role': 'user', 'content': item['instruction']},
            {'role': 'assistant', 'content': item['response']},
        ]
    })

with open(f'{outdir}/sft_dataset.jsonl', 'w') as f:
    for item in sft_data:
        f.write(json.dumps(item) + '\n')

print(f'Final dataset: {len(sft_data)} examples (from {len(generated)} raw)')

# Save manifest data
with open(f'{outdir}/stats.json', 'w') as f:
    json.dump({
        'seeds': len(seeds),
        'generated': len(generated),
        'filtered': len(filtered),
        'deduped': len(deduped),
        'final': len(sft_data),
    }, f, indent=2)
"

echo "=== Lab 06 Complete ==="
echo "Dataset: $OUTDIR/sft_dataset.jsonl"
echo "Stats: $OUTDIR/stats.json"
