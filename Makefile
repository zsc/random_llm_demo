PY ?= python
MODEL ?= gpt2

setup:
	$(PY) -m pip install -r requirements.txt

run_bias:
	$(PY) scripts/01_next_token_bias.py --model $(MODEL) --prompt_id base

run_logit_lens:
	$(PY) scripts/02_logit_lens_digits.py --model $(MODEL) --prompt_id base

run_patching:
	$(PY) scripts/03_patching_activation.py --model $(MODEL)
	$(PY) scripts/04_patching_heads.py --model $(MODEL)

run_sweep:
	$(PY) scripts/05_prompt_sweep.py --model $(MODEL) --config configs/prompts.yaml
