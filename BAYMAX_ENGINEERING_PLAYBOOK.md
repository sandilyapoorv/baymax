# Baymax Optimization Playbook (`5.88 -> 30.71 tok/s` + 64K Context + Agent Harness)

Complete engineering record of every C-engine, I/O, memory, speculative-decoding, KV-cache, and agent-harness optimization implemented in `local-ai` for **Baymax (`baymax v_1_35b` / `baymax_engine`)** — keeping unchanged `Qwen3.6-35B-A3B` `Q4_K_M` weights under a strict **12.5 GiB RAM ceiling (`13.0 GiB` hard cap)** — along with concrete guidance on porting each technique to a **localized mobile AI app** (Android / iOS).

---

## 1. End-to-End Measured Speed Progression

Baseline hardware: hybrid Intel laptop CPU (**4 P-cores / 8 threads `cpus 0-7` + 4 E-cores `cpus 8-11`**, AVX2 + AVX-VNNI + F16C, ~15 GiB host RAM, Btrfs NVMe SSD).

| Stage | Cold Turn 1 | Warm Turn / Repeat | Notes & Key Lever |
|---|---|---|---|
| **Baseline (`4P, MTP=3, LOOKUP=1, CoW`)** | `5.88 tok/s` | — | `13.39 ms/draft`, unbatched verify, SSD CoW overhead |
| **Step 1 (`8T, MTP=7, VOCAB=16000` row-major)** | `8.58 tok/s` | `12.16 tok/s` | `1.87 ms/draft` (7x faster MTP drafting) |
| **Step 2 (`NOCOW` + `_Thread_local` `O_DIRECT` + `COLI_NO_OMP_TUNE=1`)** | `9.70 tok/s` | `12.63–13.23 tok/s` | Eliminated Btrfs CoW overhead, per-read heap allocs & spin locks |
| **Step 3 (Skew-weighted caps + `_Thread_local` MoE scratch)** | `6/6` prompts faster (`9.16–12.31 tok/s`) | `-3.2 GiB` SSD reads | Reallocated slots from middle layers (`7.2%` miss) to hot edge layers (`31.9%` miss) |
| **Step 4 (`W=0.22, MIN=3, PILOT=0`, `10.9 GiB` clamp)** | **`12.34 tok/s`** | **`19.40 tok/s`** | Tail-expert SSD-miss skip (`2.2 MiB/tok` warm SSD, `89.1%` MTP acc) |
| **Step 5 (Batched `lm_head` + `GQ_Q6_K_R16` + cached `q8r16` draft + verify DeltaNet)** | **`16.76 tok/s`** (`25.67` decode, `thinking=low`) | **`26.10–26.21 tok/s`** (`thinking=low`) · **`25.19` mean / `30.71 tok/s` peak** (`thinking=off`) | `lm_head_s`: `1.175s -> 0.296s`; `attention_s`: `1.728s -> 1.098s` |
| **Step 6 (`64K` ctx + `Q36_KV=q8` symmetric int8 KV)** | **`22.59 tok/s` decode** (`64` tok, `thinking=low`, `9.36 GiB` RSS) | — | **`0.63 GiB`** total KV at `ctx=65536`, kept `89` expert slots/layer |

---

## 2. Core Inference & Speculative Engine Optimizations (`colibri/c/`)

### 2.1 Multi-Token Prediction (MTP) Speculative Decoding + 16k Draft Vocab Pruning
* **Files:** [colibri/c/qwen36_mtp.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36_mtp.h), [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py)
* **What we changed:**
  * Enabled native MTP drafting (`Q36_MTP=1`, `Q36_MTP_DRAFTS=7`, `Q36_MTP_PSTEP=1`).
  * Pruned the MTP head's `lm_head` projection from full vocabulary (`248,320` tokens) down to the top **`16,000` active tokens (`Q36_MTP_VOCAB=16000`)**, covering `~99.2%` of token picks while shrinking per-draft compute cleanly.
  * Added `q36_mtp_ensure_dvoc()` caching contiguous **`q8r16`** interleaved rows (`voc_dvoc`) and persisting `.coli_vocab` to disk so subsequent starts skip rebuilding it.
  * Combined with prompt-lookup drafting (`COLI_LOOKUP=1`, `COLI_LOOKUP_DRAFTS=5`) for repeated code/identifiers (`3.50`–`3.57` tokens accepted per forward pass, `70–89%` MTP acceptance).
* **Result:** Draft cost fell from `13.39 ms/draft` -> `1.87–2.13 ms/draft`.

### 2.2 Batched Verify `lm_head` + Restored `GQ_Q6_K_R16` SIMD Interleaving
* **Files:** [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [colibri/c/ggml_quants.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/ggml_quants.h)
* **What we changed:**
  * Previously, verifying `S` speculative tokens read `m->lm_head` (`Q6_K` dense projection) separately per row inside `step_ex_control()`.
  * Batched all `nlogits` verify rows into a single `matmul_d` pass (reusing one read of `lm_head` across all draft rows simultaneously) and restored **`GQ_Q6_K_R16`** 16-row AVX2/AVX-VNNI weight interleaving inside `load_tq()`.
* **Result:** `lm_head_s` dropped from **`1.175s -> 0.296s–0.314s`** (~`3.8×` faster!).

### 2.3 Fused L2-Resident Multi-Row Verify DeltaNet
* **Files:** [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c)
* **What we changed:**
  * `Qwen3.6-35B-A3B` uses **30 Gated DeltaNet (`linear_attention`) layers + 10 full-attention layers**.
  * Enabled the L2-resident head-parallel `deltanet()` kernel for `m->snap_rows > 0` speculative verify batches, snapshotting per-head/per-channel recurrent + convolution state cleanly for exact rollback if a draft rejects.
* **Result:** `attention_s` dropped from **`1.728s -> 1.098s`**.

### 2.4 Miss-Aware Tail-Expert Skipping (`W=0.22`, `MIN=3`, Free-Ride Batch Sharing)
* **Files:** [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [colibri/c/coli_env.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/coli_env.h), [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py)
* **What we changed:**
  * `Qwen3.6-35B-A3B` activates top-8 of 256 experts per token, heavily skewed toward high-weight first choices.
  * Added opt-in `Q36_MISS_DROP_W=0.22` and `Q36_MISS_MIN_KEEP=3` on `baymax` profile (while keeping `W=0.0` exact lossless top-8 on `balanced` profile):
    1. Always execute **every expert already cached in RAM** (zero SSD cost).
    2. Always **free-ride on any SSD-miss expert** already being loaded for another token in the same speculative verify batch.
    3. Drop weak SSD-miss tail experts below threshold `W` once at least `min_keep` experts remain, and **renormalize router weights** over kept experts.
* **Measured A/B vs quality sweep (`160` tok):**
  * Exact top-8: `8.18` cold / `9.97` warm (`186.8 MiB/tok` SSD).
  * `W=0.22, MIN=3`: `12.05` cold / **`18.69 tok/s` warm (`2.2 MiB/tok` SSD!)** with coding & reasoning benchmarks passing.
  * `W=0.30, MIN=3`: introduced minor LaTeX formatting glitches (`\impl`), so **rejected**.

### 2.5 Skew-Weighted Per-Layer Expert Cache Rebalancing
* **Files:** [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [models/qwen36-35b-heretic/.baymax_layer_caps.txt](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/models/qwen36-35b-heretic/.baymax_layer_caps.txt)
* **What we changed:**
  * Profiled per-layer cache misses (`Q36_LAYER_STATS_FILE`) and discovered **`4.4×` layer miss skew**: early/late layers (`L00: 31.9%`, `L01: 25.2%`, `L39: 16.4%`) missed far more often than middle layers (`L19: 7.2%`).
  * Added `Q36_LAYER_CAPS_FILE` distributing the same total RAM slot pool non-uniformly (`min=53–64` in calm middle layers up to `238–256` in high-churn edge layers).
* **Result:** Same exact total RAM + 100% lossless, `-3.2 GiB` fewer NVMe reads across 720 tokens (`6/6` prompts faster).

### 2.6 `_Thread_local` MoE & `O_DIRECT` Scratch + Pinning Hot Experts
* **Files:** [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py)
* **What we changed:**
  * Replaced per-layer `calloc`/`malloc`/`free` inside `moe_gq_run()` and `O_DIRECT` expert reads with `_Thread_local` reusable buffers + `Q36_DIRECT=1` (bypassing Linux OS page cache double-buffering) + `Q36_EVICT=freq` + `HOT=24`, `WARMUP=12`, and persisted `.baymax_hot.pin` (`Q36_PIN_FILE`).
  * Set **`NOCOW` (`chattr +C`)** on the model files/directory on Btrfs to eliminate copy-on-write extent fragmentation during direct NVMe streaming.

### 2.7 Symmetric Per-Row `int8` KV Cache (`Q36_KV=q8`) -> 64K Context
* **Files:** [colibri/c/kv_q8.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/kv_q8.h), [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c), [colibri/c/qwen36_mtp.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36_mtp.h), [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py)
* **What we changed:**
  * Replaced FP16 KV rows (`512` bytes per `head_dim=256` head/token) with inline **`[float scale][int8_t q[256]]` (`260` bytes/row)** plus custom AVX2 `_mm256_cvtepi8_epi32 -> _mm256_fmadd_ps` grouped `dot_lanes` (`x1/x2/x4`) and `axpy` (`x1/x2/x4`).
  * Scales once per row outside the vector loop, uses **zero lookup tables**, halves DRAM KV bandwidth, and integrates automatically with `prefix_store`, `q36_park`, `q36_seq_alloc`, and `qwen36_mtp.h`.
* **Result:** Full **`65,536` (`64K`) context** fits in **`0.63 GiB`** reserved (`demand-zero` physical allocation so short turns use ~20 MiB), keeping **`89` expert slots/layer** (`9.36 GiB` RSS, **`22.59 tok/s` cold decode**).

### 2.8 Hybrid CPU Core Pinning & OpenMP Spin Elimination
* **Files:** [src/local_ai/hardware.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/hardware.py), [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py)
* **What we changed:**
  * Discovered P-cores vs E-cores directly from `/sys/devices/system/cpu/` (`4P = cpus 0-7`, `4E = cpus 8-11`), pinning compute `OMP_NUM_THREADS=8` strictly onto P-cores (`0-7`) while isolating the Python HTTP gateway, CLI/TUI, and I/O threads onto E-cores (`8-11`).
  * Disabled `omp_tune` busy spinning (**`COLI_NO_OMP_TUNE=1`**), which otherwise burns P-cores while `O_DIRECT` threads wait on SSD I/O.
  * Set **`PILOT=0`** on fast profile (after A/B proved `PILOT=1` hurt tail-skip warm speed: `12.87` vs `18.69 tok/s`, `60.4` vs `2.2 MiB/tok`).

### 2.9 Hard RAM Guardrails & Zero-Orphan Process Lifecycle
* **Files:** [src/local_ai/engine.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/engine.py), [colibri/c/qwen36.c](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/qwen36.c)
* **What we changed:**
  * Hard cap at **`13.0 GiB`** (`RAM_GB=12.5` target) clamped automatically against live `MemAvailable` preserving `1.4 GiB` OS headroom (`compute_safe_ram_budget()`), plus `systemd-run --user` `MemoryMax=13312M` cgroup when detached.
  * Kernel **`PR_SET_PDEATHSIG(SIGKILL)`** (`Q36_PARENT_DEATH_SIG=9`) and shared Konsole session group so closing the terminal or parent CLI kills all child engine processes instantaneously (`0.5s`, releasing all ~9–12 GiB RAM back to the OS).

---

## 3. Agent Harness, Context & UX Optimizations (`src/local_ai/`)

Even the fastest engine feels slow if the agent harness wastes turns, breaks prompt KV prefix caches, or buffers replies until completion. We fixed all four:

1. **Constant Byte-0 Prefix Lock ([app.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/app.py), [client.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/client.py)):**
   * Kept `system` prompt + `TOOL_SCHEMAS` (all **22 compact tools**, `<7.2 KB`) **100% invariant** across turns, injecting dynamic date/time & `cwd` inside the first `user` message prefix (`today: 2026-12-15`) and keeping `COLI_PREFIX_STORE=1` (`128 MiB`) + `COLI_KV_PREFIX=1` so multi-turn DeltaNet + KV state reuses across turns (`TTFT ~0.016s–0.1s` warm!).
   * On forced final synthesis steps, switched `eff_thinking="off"` softly **without dropping `tools`**, avoiding multi-minute full DeltaNet re-prefills.
2. **Sub-Millisecond Native Hidden-State Decision Gate ([baymax_head.h](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/colibri/c/baymax_head.h), [baymax_head.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/baymax_head.py)):**
   * Laya-style split-conformal linear heads serialized in compact `BMHD` binary (~`115 KiB`), running in **`0.036 ms`** directly on the prefilled hidden state (`route_lane`, `web_cat`, `think_effort`, `needs_plan`) to set adaptive thinking (`off`/`low`/`medium`) cleanly and draft quick plans before dropping thinking effort for fast execution.
   * Recalibrates from logged turn telemetry via `baymax gate recalibrate --from-logs`.
3. **Adaptive Confidence Loop, SQLite FTS5 KB & AST Repo Map ([kb.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/kb.py), [tools.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/tools.py), [harness.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/harness.py)):**
   * SQLite FTS5 + AST `symbols` table (`repo_map` / `/map`) + `<2ms` incremental `index_file()` + `ast.parse` fast lint on every edit, saving massive prompt context instead of stuffing raw files into RAM.
   * `LoadGovernor` scales `max_context_chars` (`160,000` normal / `64,000` tight / `24,000` critical), prunes stale tool outputs, and tracks `gate_logs.jsonl`.
4. **Zero-Lag Token Streaming ([formatting.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/formatting.py), [app.py](file:///home/shiv/Sandilyapoorv/still%20alive%20and%20breathing/local-ai/src/local_ai/app.py)):**
   * Replaced newline-stalled Markdown rendering with mid-line token-by-token `TerminalMarkdownStream._try_stream_partial()`, and replaced whole-response `defer_stream` buffering with a **180-char lookahead** that immediately streams the rest of the reply live.

---

## 4. Failed / Reverted Experiments (Important Lessons to Avoid Repeating)

1. **`omp single` merged parallel region inside `moe_gq_run()`:** Regressed `quicksort_warm` from `12.70 -> 11.60 tok/s` under `COLI_NO_OMP_TUNE=1`. Keep simple clean parallel regions over small work lists.
2. **Thread-count cutoff `par = (n >= 16)`:** Slower (`10.29s` vs `10.19s`) than `n > 1` parallel dispatch.
3. **`PILOT=1` async prefetch alongside tail-expert skipping (`W=0.22`):** Prefetcher kept reading skipped experts from SSD (`60.4 MiB/tok` vs `2.2 MiB/tok` -> slowed `18.69 -> 12.87 tok/s`). Disable aggressive speculative expert prefetcher when dropping tail misses.
4. **Over-aggressive `Q36_MISS_DROP_W=0.30`:** Degraded token output formatting (`\impl` glitch). `0.22` (`min_keep=3`) was the empirical sweet spot.
5. **Unbounded `defer_stream` + newline-blocking Markdown renderer:** Made a 25 tok/s engine *feel* frozen for 20+ seconds before dumping all text at once.

---

## 5. How to Port Every Win to Your Mobile Localized-AI App

On mobile SoCs (Android Snapdragon/MediaTek, iOS Apple Silicon), tight unified LPDDR RAM and memory bandwidth bottleneck local inference the same way they do on this laptop. Apply these in priority order:

| Mobile Bottleneck | Exact Port From Baymax | Mobile Implementation Target (Android NDK / iOS) |
|---|---|---|
| **1. Memory Bandwidth & RAM Ceiling** | **Q8 symmetric per-row KV cache (`kv_q8.h`) + 4-bit weights** | Quantize KV cache to symmetric `int8` (`[float scale + int8[head_dim]]`) using ARM NEON (`vdotq_s32` / `i8mm`). Halves KV DRAM traffic vs FP16 and lets long context (e.g., 32K–64K) fit inside phone RAM limits. |
| **2. Slow Decode per Forward Pass** | **MTP / Eagle / Prompt-Lookup Speculative Decoding + Pruned `16K` Draft Vocab** | If using a model with an MTP head (Qwen3.5/3.6, DeepSeek) or small draft + prompt lookup for code/UI text, prune draft `lm_head` to top `16K` tokens in row-major `q8` and batch-verify drafts in one dense `matmul`. |
| **3. Flash/UFS Model Streaming (Large MoE / Tight RAM)** | **Freq/Hot-Pinned Expert Cache + Skewed Layer Caps + Unbuffered I/O + Tail-Skip** | Keep dense layers resident in RAM + cache top hot experts pinned in a fixed pool, allocate larger cache caps to front/back MoE layers (`L00..L04, L_last`), read cold experts with unbuffered/direct I/O (`O_DIRECT` / `F_NOCACHE`), and skip weak flash-miss tail experts (`W ~ 0.22`). |
| **4. Thermal Throttling & Thread Contention** | **Pin Compute strictly to Prime/Performance Cores + No Spin-Wait** | On Android (`sched_setaffinity` via `/sys/devices/system/cpu/` `cpu_capacity`) / iOS (`NSQualityOfServiceUserInteractive`), pin matmul workers **strictly to Prime + Performance cores**; move network, UI, DB, and disk preloading onto Efficiency cores. Disable busy-wait spinlocks (`OMP_WAIT_POLICY=PASSIVE`). |
| **5. Slow Turn-2+ Latency (`TTFT`)** | **Byte-0 Static Prompt Prefix + In-RAM Block Prefix Store** | Never change system prompt, tool schemas, or inject timestamps at position 0. Keep dynamic metadata (`date`, GPS/screen context, RAG hits) *inside the latest user turn* so the engine reuses `KV` + `DeltaNet/SSM` state from position 0. |
| **6. Context Limits + High RAM Cost from Raw RAG** | **On-Device SQLite FTS5 + Symbol/Chunk Index + Bounded Output** | Bundle SQLite `FTS5` (built into Android & iOS natively) to index local docs, notes, messages, or code chunks on flash; retrieve only compact top-`k` JSON snippets on demand instead of bloating KV memory. |
| **7. Model "Overthinking" / Latency on Simple Prompts** | **<0.1ms Linear + Conformal Gate Head on Hidden State** | Train a tiny multi-head linear classifier (`W [C x hidden]`) on last-layer prefill hidden state to route lanes and cap reasoning effort (`off` for direct chat, `low` for lookups). |
| **8. Laggy UI / Sudden Text Dump** | **Zero-Line-Wait Token Renderer + Bounded Lookahead** | Stream every Markdown token immediately as soon as the short line prefix isn't a heading/fence marker; never hold full replies in JS/Swift/Kotlin bridges or regex formatters waiting for `\n` or EOF. |
| **9. OS Low-Memory Killer (`LMK` / Jetsam) Crashes** | **Hard Available-RAM Clamp + Clean Process Teardown** | Query `ActivityManager.MemoryInfo` (Android) / `os_proc_available_memory()` (iOS) *before* allocating expert/KV pools, preserve safe OS headroom, and tie native engine lifetimes strictly to foreground/lifecycle cleanup. |
