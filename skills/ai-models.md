# Local AI Models & Inference Playbook (Calibrated: Fedora 45)

## Verified Local Hardware & Engine State
- **Host:** Intel Core 5 210H (`4P + 4E`, `12` logical threads, AVX2 + AVX-VNNI), `15 GiB` RAM, PCIe 4 NVMe (`149 GiB` free on `/home`).
- **Active workspace:** `local-ai/` with native C engine `colibri/c/qwen36` (symlinked as `colibri/c/baymax_engine`).
- **Models in `models/`:**
  - `qwen36-35b-heretic-ram12` (**active**, `12.60 GB`, 100% RAM-resident `expert-mixed-v1` — ~28–31 tok/s on `4P` phys cores, `MTP_DRAFTS=3`, `PSTEP=1`, `TOPK=4`, `Q36_KV=q8`).
  - `qwen36-35b-heretic` (`21.78 GB`, **fallback oracle — NEVER delete or overwrite**).
- **Python ML env:** prefer `uv venv --python 3.12` when PyTorch/HF/ONNX wheels lack Python `3.15` builds.

## Memory & Safety Rules
- Keep total engine RSS under `12.50 GiB` (cgroup `MemoryHigh=12800M`, `MemoryMax=13312M`, preserve `>= 0.8 GiB` OS headroom).
- Never delete an existing model directory or overwrite a reference GGUF before verifying the replacement's SHA/size, load, and exact output quality.
- Before claiming a model release/benchmark is "latest" or quoting parameter counts/URLs, verify via `web_research` against primary sources (Hugging Face, arXiv, official GitHub).

## Engine & Kernel Benchmarking Protocol
1. Keep variables controlled: same `SEED=42`, same prompt file, same `N_NEW`, `USAGE_SAVE=0`, record `TTFT`, `tok/s`, `tokens/forward`, `acceptance%`, `rho`, and `PEAK RSS`.
2. Any speculative decoding / kernel / quantization change MUST pass **exact greedy token match** vs `Q36_MTP=0` (or documented cosine/perplexity delta for lossy quants) before enabling by default.
3. For standalone `qwen36` runs:
   ```bash
   SNAP=models/qwen36-35b-heretic-ram12 Q36_KV=q8 Q36_HYBRID_CORES=2 OMP_NUM_THREADS=4 \
     Q36_MTP=1 Q36_MTP_DRAFTS=3 Q36_MTP_PSTEP=1 Q36_MTP_TOPK=4 \
     ./colibri/c/qwen36 0 4 /tmp/prompt.txt
   ```
4. Pre-fault large speculative buffers (`snap_rec`) at allocation time so lazy page faults do not poison `SpecGate` timing estimates.
5. Note: `run_command` builds in `colibri/c/` use `make -C colibri/c -j4 qwen36`; restart any running `baymax` server after recompiling.
