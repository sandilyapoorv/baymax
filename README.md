# Baymax ♥ — made by Apoorv Sandilya

**Baymax ♥** is a local-first autonomous terminal coding agent powered by **`baymax_engine`** — a **100% original, clean-room C11 inference engine** built from scratch in `native/baymax_engine/` with zero external inference dependencies, cross-platform hardware acceleration (**Linux x86-64 AVX-VNNI/AVX2**, **Apple Silicon Metal & ARM NEON**, **NVIDIA CUDA**, and **native Windows C11**), an automatic 3-tier **GPU / RAM / SSD auto-tuner**, a 5-step interactive onboarding wizard, a 6-stage `/auto` & `/build` project orchestrator, and an AST/FTS5 local code knowledge base.

Licensed under the **Apache License 2.0**.

---

## One-Command Install (Linux, macOS, Windows)

- **Linux & macOS (Apple Silicon `M1–M4` and Intel):**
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

Each installer sets up Python 3.12+ in `.venv`, compiles `native/baymax_engine` with the best backend available on your machine (Metal on Apple Silicon, CUDA on NVIDIA with `nvcc`, or optimized CPU fallback), runs `--self-test`, installs the `baymax` launcher in `~/.local/bin`, and prints your auto-tuned hardware placement plan.

### Manual Engine Builds

```bash
make -C native/baymax_engine all        # Linux/macOS CPU (AVX-VNNI / AVX2 / NEON / scalar)
make -C native/baymax_engine CUDA=1     # Linux NVIDIA CUDA (bxe_cuda.cu)
make -C native/baymax_engine METAL=1    # macOS Apple Silicon Metal (bxe_metal.m)
native\baymax_engine\build_windows.bat  # Windows native (MinGW-w64 gcc or MSVC cl)

./native/baymax_engine/baymax_engine --self-test
```

---

## Supported Chips, Accelerators & Approximate Speeds

| Platform / Chip | Engine Backend | Key Optimizations | Micro 4B | Balanced 9B | Baymax v1 35B MoE |
| --- | --- | --- | --- | --- | --- |
| **Intel / AMD x86-64 CPU** *(16 GiB, `48 GB/s` DDR5)* | `native_c11` (`AVX-VNNI` / `AVX2` / `FMA`) | Hybrid P/E-core Dekker pool (`0%` idle CPU), `4`-row SIMD `dot4`, `O_DIRECT` + `io_uring` NVMe tier | `~18–26 tok/s` | `~10–15 tok/s` | `~17 tok/s` (`ram12`) · `~10–11 tok/s` (`21G` NVMe) |
| **Apple Silicon (`M1/M2/M3/M4`, `16–24 GiB` unified)** | `bxe_metal.m` (Metal) + ARM `NEON` | `MTLResourceStorageModeShared` zero-copy unified memory, `simd_sum` shaders, `F_NOCACHE`, macOS QoS | `~60–90 tok/s` | `~35–55 tok/s` | `~30–48 tok/s` (in-RAM) · `~15–22 tok/s` (NVMe) |
| **Apple Silicon Pro / Max (`24–64 GiB` unified)** | `bxe_metal.m` (Metal) + ARM `NEON` | Full unified-memory residency across high-bandwidth memory (`200–400 GB/s`) | `~110–160 tok/s` | `~65–100 tok/s` | `~65–110+ tok/s` |
| **NVIDIA RTX 4060 / 4070 / 5050 Laptop (`8–12 GiB` VRAM)** | `bxe_cuda.cu` (CUDA) | Warp-reduced (`__shfl_down_sync`) kernels for all 8 quant formats, dense+hot VRAM / cold RAM split | `~80–150 tok/s` | `~45–80 tok/s` | `~25–55 tok/s` |
| **NVIDIA RTX 3090 / 4090 (`24 GiB` VRAM)** | `bxe_cuda.cu` (CUDA) | Entire `21G Q4_K_M` MoE fits resident inside VRAM | `~180–250+ tok/s` | `~120–180 tok/s` | `~130–200 tok/s` |
| **AMD GPUs (ROCm)** | Auto-detected | Linux DRM VRAM discovery & 3-tier placement plan | varies | varies | varies |
| **Windows Native (`x86_64`) / WSL2** | `bxe_compat.h` Win32 C11 | `MapViewOfFile`, `FILE_FLAG_NO_BUFFERING`, `GlobalMemoryStatusEx`, `SetThreadAffinityMask`, `WS2_32` | `~18–26 tok/s` | `~10–15 tok/s` | `~10–17 tok/s` (CPU) · GPU speed w/ CUDA |

*Note: Speeds are realistic approximate decode ranges for `B=1` interactive coding. Exact throughput depends on memory bandwidth, power profile (AC vs battery), context length, and NVMe speed.*

---

## Automatic 3-Tier Hardware Auto-Tuner (`baymax hardware`)

Run `baymax hardware` (or `baymax hardware --json`) to inspect your machine and compute the safest **GPU / RAM / SSD** split automatically:

- **Discrete GPUs (`cuda` / `rocm`):** Pins dense trunk + KV + top-`N` hot experts into `VRAM - 0.8 GiB`, spills remaining weights into safe system RAM, and streams any overflow from NVMe.
- **Unified Memory GPUs (`metal` on Apple Silicon):** Uses the shared pool **without double-counting RAM + VRAM**, overflowing to SSD via `F_NOCACHE`.
- **CPU-Only Hosts:** Clamps RAM to preserve OS headroom (`0.8–1.5 GiB`, max `12.5 GiB` on `15–16 GiB` laptops) and streams cold experts via `O_DIRECT`.
- **Manual override flags:** `--ram-gb <G>` and `--gpu-vram-gb <G>` (`0` forces CPU-only; `-1` auto-detects).

---

## 100% Original Clean-Room `baymax_engine` Architecture

Everything under `native/baymax_engine/` is authored from scratch with zero external inference libraries:

| File | Responsibility |
| --- | --- |
| `baymax_engine.c` | CLI entrypoint, `--inspect`, `--self-test` (all quant/KV/DFA/GPU checks), `--gpu-vram-gb` |
| `bxe_gguf.h` | Zero-repack GGUF v2/v3 parser & tensor directory |
| `bxe_quants.h` | Exact kernels for `F32`, `F16`, `BF16`, `Q8_0`, `Q2_0`, `Q2_K`, `Q4_K`, `Q6_K` (`AVX-VNNI`/`AVX2`/`ARM NEON`/scalar) |
| `bxe_pool.h` | Lock-free Dekker compute thread pool (`0.00%` idle CPU) with Linux affinity, macOS QoS, and Win32 affinity |
| `bxe_kv_q8.h` | Symmetric per-row `int8` KV cache (`0.64 GiB` at `64K` ctx for 35B MoE) |
| `bxe_cache.h` | `O_DIRECT` / `io_uring` (Linux), `F_NOCACHE` (macOS), and `FILE_FLAG_NO_BUFFERING` (Windows) MoE expert cache |
| `bxe_gpu.h` | Unified zero-overhead C GPU ABI (`CUDA=1`, `METAL=1`, or inline CPU stubs) |
| `bxe_cuda.cu` | Clean-room NVIDIA CUDA warp-per-row kernels for all 8 tensor formats + VRAM budget manager |
| `bxe_metal.m` | Clean-room Apple Silicon Metal unified-memory compute shaders (`simd_sum`) for all 8 tensor formats |
| `bxe_compat.h` | Native Windows / POSIX portability layer (`MapViewOfFile`, `_aligned_malloc`, Win32 pthread & socket shims) |
| `bxe_gbnf.h` | Live XML `<tool_call>` byte DFA grammar mask |
| `bxe_head.h` | `BMHD` v1 decision head loader |
| `bxe_model.h` | Hybrid Gated DeltaNet + Full Attention + MoE SwiGLU engine with automatic VRAM pinning & prefix snapshots |
| `bxe_server.h` | `--serve-stdio` & `--serve-http` (`/health`, `/v1/models`, `/profile`) |

---

## First-Run 5-Step Setup Wizard

On first launch, Baymax runs an interactive **5-step setup wizard** (re-run anytime with `/setup` or `baymax setup`):
1. **Your name** — personalizes the prompt and assistant memory locally in `.baymax/profile.json`.
2. **Projects folder** — default workspace root (default: `~/BaymaxProjects`).
3. **Default permission mode** — `ask`, `auto-edit` (recommended), or `yolo`.
4. **Role & style notes** — optional one-liner so Baymax adapts to your workflow immediately.
5. **Model & speed onboarding** — detects your OS, CPU cores, SIMD ISA (`AVX-512` / `AVX-VNNI` / `AVX2` / `NEON`), GPU, and RAM; shows expected **decode & prefill tok/s** for each tier; validates download input (`y`, URL, or valid `.gguf` path) so skipping by mistake never leaves you offline.

---

## Models & Hugging Face Downloads

| Tier | Quant / Format | Hugging Face Repo | Direct GGUF |
| --- | --- | --- | --- |
| **Baymax v1 35B MoE (Flagship)** | Native MTP `Q4_K_M` | [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF) | [Q4_K_M.gguf](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF/resolve/main/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf) |
| **Baymax Compact 35B MoE** | `UD-Q2_K_XL` | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | [00001-of-00002.gguf](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf) |
| **Baymax Micro 4B (8 GiB laptops)** | `IQ4_XS` | [mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF) | [IQ4_XS.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf) |
| **Baymax Ultra-Light 2B (sidekick)** | `Q4_K_M` | [mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF) | [Q4_K_M.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf) |

---

## CLI & Slash Commands

```bash
baymax                          # Start Baymax Engine (or configured endpoint) + open REPL
baymax --version                # Show version & creator attribution
baymax setup                    # Re-run interactive onboarding & model setup
baymax setup --status           # Print detected hardware & estimated tok/s table
baymax hardware                 # Show CPU/GPU/RAM/storage + 3-tier auto-tuned placement plan
baymax hardware --json          # Same output as machine-readable JSON
baymax start --profile baymax   # Start local Baymax Engine (baymax | quality | balanced | lean)
baymax status                   # Check engine health, RAM, and CPU affinity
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

---

## License

**Apache License 2.0** — **Baymax ♥, made by Apoorv Sandilya**. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
