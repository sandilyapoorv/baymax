# Baymax

Local-first terminal coding agent and native C11 inference engine (`baymax_engine`) for Linux, macOS, and Windows. By Apoorv Sandilya.

- **Native engine:** C11 (`native/baymax_engine/`) with zero external inference dependencies — AVX-VNNI/AVX2, ARM NEON, NVIDIA CUDA, Apple Silicon Metal, and Win32 support.
- **Hardware auto-tuner:** Detects CPU topology, SIMD ISA, GPU VRAM, RAM, and storage, then computes a safe GPU / RAM / SSD placement split.
- **Agent workflow:** 5-step first-run setup, `/auto` & `/build` project orchestrator, AST/FTS5 local code index, and live XML `<tool_call>` grammar masking.

Licensed under the [Apache License 2.0](LICENSE).

---

## Install

**Linux & macOS (Apple Silicon and Intel):**
```bash
git clone https://github.com/sandilyapoorv/baymax.git
cd baymax
./install.sh
baymax
```

**Windows (PowerShell or CMD):**
```powershell
git clone https://github.com/sandilyapoorv/baymax.git
cd baymax
.\install.ps1   # or double-click install.bat
baymax
```

Each installer sets up a Python 3.12+ `.venv`, builds `native/baymax_engine` with the best backend available on the host (Metal on Apple Silicon, CUDA when `nvcc` is present, or CPU), runs `--self-test`, installs the `baymax` launcher in `~/.local/bin`, and prints your hardware placement plan.

---

## Building the Engine

```bash
make -C native/baymax_engine all        # Linux / macOS CPU (AVX-VNNI, AVX2, NEON, scalar)
make -C native/baymax_engine CUDA=1     # Linux NVIDIA CUDA (bxe_cuda.cu)
make -C native/baymax_engine METAL=1    # macOS Apple Silicon Metal (bxe_metal.m)
native\baymax_engine\build_windows.bat  # Windows native (MinGW-w64 gcc or MSVC cl)

./native/baymax_engine/baymax_engine --self-test
```

---

## Supported Hardware

| Platform / Chip | Backend | Notes | Micro 4B | Balanced 9B | Baymax v1 35B MoE |
| --- | --- | --- | --- | --- | --- |
| **Intel / AMD x86-64 CPU** *(16 GiB, `48 GB/s` DDR5)* | `native_c11` (`AVX-VNNI` / `AVX2` / `FMA`) | P/E-core pool (`0%` idle CPU), 4-row SIMD `dot4`, `O_DIRECT` + `io_uring` | `~18–26 tok/s` | `~10–15 tok/s` | `~17 tok/s` (`ram12`) · `~10–11 tok/s` (`21G` NVMe) |
| **Apple Silicon (`M1–M4`, `16–24 GiB` unified)** | `bxe_metal.m` (Metal) + `NEON` | Zero-copy unified memory, `simd_sum` shaders, `F_NOCACHE`, macOS QoS | `~60–90 tok/s` | `~35–55 tok/s` | `~30–48 tok/s` (in-RAM) · `~15–22 tok/s` (NVMe) |
| **Apple Silicon Pro / Max (`24–64 GiB` unified)** | `bxe_metal.m` (Metal) + `NEON` | High-bandwidth unified memory (`200–400 GB/s`) | `~110–160 tok/s` | `~65–100 tok/s` | `~65–110+ tok/s` |
| **NVIDIA RTX 4060 / 4070 / 5050 Laptop (`8–12 GiB`)** | `bxe_cuda.cu` (CUDA) | Warp-reduced kernels for all 8 quant formats; dense+hot VRAM, cold RAM | `~80–150 tok/s` | `~45–80 tok/s` | `~25–55 tok/s` |
| **NVIDIA RTX 3090 / 4090 (`24 GiB`)** | `bxe_cuda.cu` (CUDA) | Full `21G Q4_K_M` MoE resident in VRAM | `~180–250+ tok/s` | `~120–180 tok/s` | `~130–200 tok/s` |
| **AMD GPUs (ROCm)** | Auto-detected | Linux DRM VRAM discovery & placement plan | varies | varies | varies |
| **Windows Native (`x86_64`) / WSL2** | `bxe_compat.h` Win32 C11 | `MapViewOfFile`, `FILE_FLAG_NO_BUFFERING`, `GlobalMemoryStatusEx`, `WS2_32` | `~18–26 tok/s` | `~10–15 tok/s` | `~10–17 tok/s` (CPU) · GPU speed w/ CUDA |

*Approximate `B=1` interactive decode speeds; actual throughput depends on memory bandwidth, power profile (AC vs battery), context length, and NVMe speed.*

---

## Hardware Auto-Tuner

Run `baymax hardware` (or `baymax hardware --json`) to see your detected topology and recommended **GPU / RAM / SSD** split:

- **Discrete GPUs (`cuda` / `rocm`):** Pins dense weights, KV cache, and hot experts into `VRAM - 0.8 GiB`, spills remaining weights to system RAM, and streams any overflow from NVMe.
- **Unified Memory GPUs (`metal`):** Allocates from the shared memory pool without double-counting RAM and VRAM, overflowing to SSD via `F_NOCACHE`.
- **CPU-Only Hosts:** Reserves OS headroom (`0.8–1.5 GiB`, max `12.5 GiB` on `15–16 GiB` laptops) and streams cold experts via `O_DIRECT`.
- **Manual overrides:** `--ram-gb <G>` and `--gpu-vram-gb <G>` (`0` forces CPU-only; `-1` auto-detects).

---

## Engine Layout

| File | Responsibility |
| --- | --- |
| `baymax_engine.c` | CLI entrypoint, `--inspect`, `--self-test`, `--gpu-vram-gb` |
| `bxe_gguf.h` | GGUF v2/v3 parser & tensor directory |
| `bxe_quants.h` | `F32`, `F16`, `BF16`, `Q8_0`, `Q2_0`, `Q2_K`, `Q4_K`, `Q6_K` (`AVX-VNNI`/`AVX2`/`NEON`/scalar) |
| `bxe_pool.h` | Dekker compute pool (`0.00%` idle CPU) with Linux affinity, macOS QoS, Win32 affinity |
| `bxe_kv_q8.h` | Symmetric per-row `int8` KV cache (`0.64 GiB` at `64K` ctx for 35B MoE) |
| `bxe_cache.h` | `O_DIRECT`/`io_uring` (Linux), `F_NOCACHE` (macOS), `FILE_FLAG_NO_BUFFERING` (Windows) expert cache |
| `bxe_gpu.h` | C GPU ABI (`CUDA=1`, `METAL=1`, or inline CPU stubs) |
| `bxe_cuda.cu` | NVIDIA CUDA warp-per-row kernels for all 8 tensor formats & VRAM budget manager |
| `bxe_metal.m` | Apple Silicon Metal unified-memory compute shaders (`simd_sum`) |
| `bxe_compat.h` | Windows / POSIX compatibility layer (`MapViewOfFile`, `_aligned_malloc`, Win32 pthread/socket shims) |
| `bxe_gbnf.h` | Live XML `<tool_call>` byte DFA grammar mask |
| `bxe_head.h` | `BMHD` v1 decision head loader |
| `bxe_model.h` | Hybrid Gated DeltaNet + Full Attention + MoE SwiGLU engine with VRAM pinning & prefix snapshots |
| `bxe_server.h` | `--serve-stdio` & `--serve-http` (`/health`, `/v1/models`, `/profile`) |

---

## First-Run Setup

On first launch, Baymax walks through a 5-step setup (re-run anytime with `/setup` or `baymax setup`):
1. **Name** — saved locally in `.baymax/profile.json`.
2. **Projects folder** — default workspace root (`~/BaymaxProjects`).
3. **Permission mode** — `ask`, `auto-edit` (recommended), or `yolo`.
4. **Role & style notes** — optional one-line preference.
5. **Model & speed estimate** — detects your hardware, prints estimated decode/prefill speeds per tier, and downloads your chosen GGUF (validating input so typos never skip the download silently).

---

## Models

| Tier | Quant / Format | Hugging Face Repo | Direct GGUF |
| --- | --- | --- | --- |
| **Baymax v1 35B MoE (Flagship)** | Native MTP `Q4_K_M` | [llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF) | [Q4_K_M.gguf](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF/resolve/main/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf) |
| **Baymax Compact 35B MoE** | `UD-Q2_K_XL` | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | [00001-of-00002.gguf](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf) |
| **Baymax Micro 4B (8 GiB laptops)** | `IQ4_XS` | [mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF) | [IQ4_XS.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.IQ4_XS.gguf) |
| **Baymax Ultra-Light 2B (sidekick)** | `Q4_K_M` | [mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF) | [Q4_K_M.gguf](https://huggingface.co/mradermacher/Huihui-Qwen3.5-2B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf) |

---

## Commands

```bash
baymax                          # Start engine and open REPL
baymax --version                # Show version
baymax setup                    # Re-run setup wizard
baymax setup --status           # Hardware & estimated tok/s table
baymax hardware                 # Topology & 3-tier placement plan
baymax hardware --json          # Same output as JSON
baymax start --profile baymax   # baymax | quality | balanced | lean
baymax status                   # Engine health, RAM, and CPU affinity
baymax stop                     # Stop local engine
```

Inside the REPL:
- `/setup` — re-run onboarding & model picker
- `/auto <goal>` — 6-stage autonomous orchestrator
- `/build <goal>` — plan, approve, build & verify
- `/resume-build <job_id>` — resume a paused build
- `/skills` — domain playbooks (`android`, `web`, `deploy`, `ai-models`, `linux-sys`)
- `/mode` (`Shift+Tab`) — `ask` → `auto-read` → `auto-edit` → `yolo`
- `/thinking` (`Ctrl+T`) — `off` → `auto` → `low` → `medium` → `high` → `xhigh`
- `/undo [N]` · `/chats` · `/compact` · `/help`

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
