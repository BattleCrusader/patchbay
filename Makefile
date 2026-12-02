# small-ai — Qwen3.5-0.8B conversion + tooling
.PHONY: test full slow convert clean

test:                       ## fast checks (~15s)
	bash tools/verify.sh

full:                       ## + HF-vs-GGUF numerical fidelity (~90s, loads 1.7GB)
	bash tools/verify.sh --full

slow:                       ## + adapter-bank mechanism tests (~3min, spawns llama-server)
	.venv/bin/python poc/mb_test.py

convert:                    ## HF safetensors -> BF16 GGUF (RSS watchdog, nice 20)
	bash tools/convert_base.sh

clean:
	rm -rf tools/__pycache__
