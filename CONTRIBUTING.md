# Contributing

## The bar

Every contribution must pass `make ci`. This means:

1. **Citations verified.** Any citation `[AUTHOR-YEAR]` must exist in `docs/99-bibliography/references.bib` with a URL and date-of-access.
2. **Cross-references resolved.** Any `[M3]`, `[F2]`-style reference must point to a file with a matching `id:` in its frontmatter.
3. **Tone audit clean.** No banned phrases (leverage, delve, cutting-edge, etc.). See `tools/tone-audit/check.py` for the full list.
4. **Dataset licenses documented.** Any dataset reference must have a license field. Deny-listed datasets need explicit warnings.
5. **Eval contamination treated.** Any evaluation chapter reporting numbers must include a contamination treatment section.

## How to contribute

### Fix an error
1. Fork the repo, create a branch
2. Fix the error
3. Run `make ci` locally
4. Open a PR with evidence (e.g., link to corrected paper, screenshot of correct number)

### Add a method chapter
1. Create `docs/02-methods/<category>/<NN>-<method-name>.md`
2. Include frontmatter: `status`, `last_reviewed`, `tier`, `id`
3. Write ≥1000 words covering: mechanism, code example, hyperparameters, failure modes, comparison table
4. Add citations to `references.bib`
5. Run `make ci`

### Add a framework chapter
1. Create `docs/03-frameworks/<NN>-<framework>.md`
2. Include `framework_commit_pinned` and `framework_pin_date` in frontmatter
3. Cover: when to use, minimal example, common issues, comparison with alternatives
4. Run `make ci`

### Add a lab
1. Create `labs/<NN>-<lab-name>/` with: `README.md`, `run.sh`, `requirements.txt`, `runs/42/manifest.yml`
2. `run.sh` must support `--smoke` flag (no GPU required)
3. Declare minimum hardware tier in README frontmatter
4. Run `make ci`

### Update a stale framework pin
1. Update `framework_pin_date` in the chapter frontmatter
2. Verify the chapter content is still accurate for the new version
3. Note any breaking changes
4. Run `make ci`

## What we don't accept
- Content without citations
- Benchmark numbers without contamination checks
- Promotional content for specific companies or products
- Tutorials aimed at beginners (this is a reference, not a course)
- AI-generated content that hasn't been verified for accuracy
