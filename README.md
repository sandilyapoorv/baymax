# Baymax ♥ — made by Apoorv Sandilya

**Baymax ♥** is a local-first autonomous terminal coding agent powered by **Baymax Engine** (or any OpenAI-compatible local server). It ships with a 5-step first-run onboarding wizard, automatic hardware detection, realistic decode/prefill speed estimates, a 6-stage `/auto` & `/build` project orchestrator, fast per-file compiler repair, and an AST/FTS5 local code knowledge base.

## One-Command Install (Linux, macOS, Windows)

- **Linux / macOS (Apple Silicon & Intel):**
  ```bash
  git clone https://github.com/sandilyapoorv/baymax.git
  cd baymax
  ./install.sh
  baymax
  ```
- **Windows (PowerShell or CMD):**
  ```powershell
  git clone https://github.com/sandilyapoorv/baymax.git
  cd baymax
  .\install.ps1   # or double-click install.bat
  baymax
  ```

`baymax hardware` automatically detects your CPU topology/ISA, GPU VRAM (NVIDIA CUDA / Apple Silicon Metal / AMD ROCm), and RAM, and prints the optimal GPU / RAM / SSD split.

## Quickstart

```bash
git clone https://github.com/sandilyapoorv/baymax.git
cd baymax
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
baymax
```

On first launch, Baymax runs an interactive **5-step setup wizard** (re-run anytime with `/setup` or `baymax setup`):
1. **Your name** — personalizes the prompt and assistant memory locally in `.baymax/profile.json`.
2. **Projects folder** — default workspace root (default: `~/BaymaxProjects`).
3. **Default permission mode** — `ask`, `auto-edit` (recommended), or `yolo`.
4. **Role & style notes** — optional one-liner so Baymax adapts to your workflow immediately.
5. **Model & speed onboarding** — detects your OS, CPU cores, SIMD ISA (`AVX-512` / `AVX-VNNI` / `AVX2` / `NEON`), GPU, and RAM; shows expected **decode & prefill tok/s** for each tier; lets you pick a local model tier or connect any OpenAI-compatible endpoint (`http://.../v1`).

## Model Tiers & Typical Speed Guide

Run `baymax setup --status` to see estimates calibrated to **your** machine.

| Tier | RAM Needed | Download | Typical CPU (16 GiB AVX-VNNI) | Best For |
| --- | --- | --- | --- | --- |
| `baymax-micro-4b` | ~3.2 GiB | ~2.6 GB | ~18–26 tok/s | 8 GiB laptops, quick edits & chat |
| `baymax-balanced-9b` | ~6.8 GiB | ~5.8 GB | ~10–15 tok/s | 10–14 GiB laptops, balanced coding |
| `baymax-pro-35b` | ~11.8 GiB | ~10.5 GB | ~8–14 tok/s | 14+ GiB RAM, full Baymax v1 35B MoE |
| `custom-endpoint` | 0 GiB local | — | Server speed | Remote/local OpenAI-compatible API |

## Models & Hugging Face Downloads

Running `baymax` or `baymax setup` shows your hardware's estimated decode/prefill tok/s and lets you download any tier directly in the terminal:

| Tier | Quant / Format | Hugging Face Repo | Direct GGUF |
| --- | --- | --- | --- |
| **Baymax v1 35B MoE (Flagship)** | Native MTP `Q4_K_M` | [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF) | [Q4_K_M.gguf](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF/resolve/main/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf) |
| **Baymax Compact 35B MoE** | `UD-Q2_K_XL` | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | [00001-of-00002.gguf](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf) |
| **Baymax Micro 4B (8 GiB laptops)** | `IQ4_XS` | [mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF) | [IQ4_XS.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf) |
| **Baymax Ultra-Light 2B (sidekick)** | `Q4_K_M` | [mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF) | [Q4_K_M.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf) |

## CLI & Slash Commands

```bash
baymax                          # Start Baymax Engine (or configured endpoint) + open REPL
baymax --version                # Show version & creator attribution
baymax setup                    # Re-run interactive onboarding & model setup
baymax setup --status           # Print detected hardware & estimated tok/s table
baymax start --profile baymax   # Start local Baymax Engine (baymax | balanced | lean)
baymax status                   # Check engine health, RAM, and CPU affinity
baymax hardware                 # Show CPU topology, ISA, power state, compilers
baymax stop                     # Stop local engine cleanly
```

Inside the REPL:
- `/setup` — re-run onboarding, model picker & speed estimator
- `/auto <goal>` — autonomous 6-stage planning & build orchestrator
- `/build <goal>` — plan first, pause for approval, then build & verify
- `/resume-build <job_id>` — resume a paused or blocked build
- `/skills` — inspect domain playbooks (`android`, `web`, `deploy`, `ai-models`, `linux-sys`)
- `/mode` (`Shift+Tab`) — cycle `ask` → `auto-read` → `auto-edit` → `yolo`
- `/thinking` (`Ctrl+T`) — cycle `off` → `auto` → `low` → `medium` → `high` → `xhigh`
- `/undo [N]` · `/chats` · `/compact` · `/help`

## License

Apache License 2.0 — **Baymax ♥, made by Apoorv Sandilya**. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
