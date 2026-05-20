.PHONY: all ci ci-strict test verify-citations xref-check verify-reproductions \
       framework-pin-check eval-contamination-check audit-tone full-audit \
       labs-smoke freshness cheatsheet link-check dataset-license-check

PYTHON := python3

all: ci

ci: verify-citations xref-check audit-tone dataset-license-check eval-contamination-check
	@echo "CI passed."

ci-strict: ci verify-reproductions framework-pin-check
	@$(PYTHON) -c "import subprocess, sys; r=subprocess.run(['grep','-r','UNVERIFIED','docs/'],capture_output=True,text=True); sys.exit(1) if r.stdout.strip() else sys.exit(0)" || (echo "FAIL: UNVERIFIED markers remain in docs/" && exit 1)
	@echo "CI-strict passed."

verify-citations:
	@$(PYTHON) tools/citation-checker/check.py

xref-check:
	@$(PYTHON) tools/xref-checker/check.py

verify-reproductions:
	@$(PYTHON) tools/repro-checker/check.py

framework-pin-check:
	@$(PYTHON) tools/framework-pin-checker/check.py

dataset-license-check:
	@$(PYTHON) tools/dataset-license-checker/check.py

eval-contamination-check:
	@$(PYTHON) tools/eval-contamination-check/check.py

audit-tone:
	@$(PYTHON) tools/tone-audit/check.py

link-check:
	@$(PYTHON) tools/link-rot/check.py

full-audit: ci-strict link-check
	@echo "Full audit passed."

labs-smoke:
	@for lab in labs/*/; do \
		if [ -f "$$lab/run.sh" ]; then \
			echo "Smoke-testing $$lab..."; \
			bash "$$lab/run.sh" --smoke 2>&1 || exit 1; \
		fi; \
	done
	@echo "Labs smoke passed."

freshness:
	@$(PYTHON) -c "\
import os, datetime;\
now=datetime.date.today().isoformat();\
[print(f'  {f}') for f in (\
    f for root,_,files in os.walk('docs') for f in files if f.endswith('.md')\
) if True];\
print(f'Freshness check run: {now}')"

cheatsheet:
	@command -v pandoc >/dev/null 2>&1 || (echo "pandoc required" && exit 1)
	pandoc assets/cheatsheet.md -o assets/cheatsheet.pdf
	@echo "Cheatsheet built."

test:
	$(PYTHON) -m pytest tools/ -v
