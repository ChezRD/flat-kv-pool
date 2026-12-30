# Flat KV Pool (`--flat-kv-pool`) for `llama.cpp`

**Reduce video memory (VRAM) growth on long chats and documents for supported sparse-attention models on NVIDIA GPUs, freeing space for longer context or more cached model experts when your system has enough RAM and GPU headroom.**

## What This Does (In Plain English)

When you paste a huge prompt into a local AI model (a full codebase, a book, or a 128K to 512K conversation), `llama.cpp` normally keeps the entire conversation memory (the **KV cache**) on your graphics card. That memory grows linearly with length, quickly crowding out model weights on 6 GB to 24 GB cards and slowing everything down.

**Flat KV Pool** adds one opt-in flag (`--flat-kv-pool`) to `llama.cpp` for sparse-attention models such as `Qwen4-35B-A3B` (and falls back safely when a model, backend, or memory budget is unsupported):

- **Keeps GPU conversation memory flat:** Only the small chunks of old context the model actively looks at stay in fast GPU video memory (VRAM). The full archive sits in normal system RAM (zero SSD writes).
- **Shrinks KV buffers so you can reinvest in speed:** Cutting the GPU KV and total buffers by **1.1 GiB at 128K** and **1.9 GiB at 256K** (both vs stock `q8_0/q4_0`) lets you put more model experts in GPU memory (`--moe-cache-mib`). On a 10 GB RTX 3080, that reinvested 128K setup wrote **22% faster** than stock (with **+249 MiB** net free VRAM after reinvestment), and our 256K `q8_0/q4_0` setup wrote **37% faster** in median speed than the older `q4_0/q4_0` baseline binary (a full config-to-config comparison whose 5-run 95% confidence intervals narrowly overlap; exact numbers below).
- **Bit-exact math, honest trade-offs:** Every CUDA unit test matches full-VRAM attention bit-for-bit (`0.000e+00` max error across 3 GPU architectures). The catch: reading a brand-new huge prompt the very first time is **13% to 23% slower** (streaming from system RAM), and acceleration is currently for NVIDIA CUDA (`sm_75+`, RTX 20-series and newer) and CPU only.

---

## Measured Headline Numbers & Limits

> **Headline Result (RTX 3080 10 GB, Windows 11, `Qwen4-35B-A3B Q4_K_M` + DFlash-2, `n=5` repeats, `0` excluded):**
> Offloading QSA cold KV to pinned host RAM (`CUDA_Host`) caps 128K -> 256K GPU KV+IDX+pool growth to **`+341.25 MiB` (`24.73%`)**, saving `-905.34 MiB` KV+pool (`-1,137.34 MiB` total buffer) at 128K and `-1,944.09 MiB` vs 256K `q8_0/q4_0`. Reinvesting freed VRAM into `--moe-cache-mib` yields **`56.22`** vs **`45.92 tok/s`** (`+22.4%`) at 128K and **`38.13`** (`q8/q4`) vs **`27.87 tok/s`** (`q4/q4`, `+36.8%`) at 256K (`0.000e+00` CUDA unit-test error; [raw JSON](evidence/paper-bench.json)).
>
> **Main Limits:** Cold prefill is slower (`599.28` vs `685.75 tok/s`, `-12.6%` at 128K; `508.37` vs `660.35 tok/s`, `-23.0%` at 256K). CUDA `sm_75+` & CPU only (Vulkan/Metal fall back cleanly; use [`#34013`](https://github.com/ggml-org/llama.cpp/discussions/34013) for Vulkan/multi-GPU/4-bit indexer). Multi-architecture verification across 3 GPUs (`sm_75` 6 GB Linux, `sm_86` 10 GB Windows, `sm_89` 24 GB Linux) passes bit-exact `0.000e+00` CUDA unit tests (`3a–3j`) and gains `+17.1%` decode (`37.64` vs `32.14 tok/s`, `+2,308 MiB` free) on L4 256K and `+3.7%` (`22.54` vs `21.74 tok/s`, `+522 MiB` free) on RTX 2060 6 GB 64K (`--moe-cache-mib 0`), **but** the measured L4 512K configuration-to-configuration pair (`pool=224 MiB, moe=13,312 MiB, general_kernel` vs `stock, moe=9,216 MiB`, `n=1`) was `-36.2%` slower on decode (`21.63` vs `33.89 tok/s`, with `general_kernel` as a possible contributor not isolated from pool/MoE changes) despite saving `~3,909 MiB` KV VRAM, and tiny `--moe-cache-mib 256..512` on 6 GB cards thrashes PCIe (`9.57–11.70 tok/s`). 50-prompt parity (`45/50` vs `47/50` / `48/50`), 5-task coding (`3/5` vs `2/5` / `4/5`), and 256K T1 needles (`10/15` T1, `15/15` T2) are detailed honestly in Sections 4 & 6.

![Decode Throughput Comparison](charts/decode_speed.svg)

![GPU VRAM Scaling](charts/vram_scaling.svg)

---

## Quick Start (3 Steps, Any CUDA GPU `sm_75+`)

### Step 1: Build (One Command)

**Linux (CUDA auto-detected, or `--cpu-only`):**
```bash
./scripts/build-linux.sh
# Portable multi-GPU binary (Turing -> Hopper):
./scripts/build-linux.sh --arch "75;80;86;89;90"
```

**Windows (PowerShell, CUDA auto-detected, or `-CpuOnly`):**
```powershell
.\scripts\build-windows.ps1
# Specific GPU arch (e.g. RTX 30-series = 86, RTX 40-series = 89):
.\scripts\build-windows.ps1 -Arch "86"
```

Both scripts fetch pinned `llama.cpp` (`d2413ce`), apply [`patches/flat-kv-pool-b13526.patch`](patches/flat-kv-pool-b13526.patch), build `llama-server`, `llama-cli`, `test-flat-kv-pool`, and (when CUDA is enabled) `test-flat-kv-pool-cuda`, and run the bit-exact unit test suite automatically.

### Step 2: Run With One Flag (`--flat-kv-pool`)

Add `--flat-kv-pool` (shorthand for `--flat-kv-pool-mib auto`) to any `llama-server` or `llama-cli` command. It checks live GPU VRAM and available host RAM before allocating, auto-sizes the cold pool for your card, prints a one-line memory summary at startup, and falls back safely if your model or backend is unsupported.

**6 GB GPU (e.g., RTX 2060 / 3060 Laptop — auto-sizes to `~65 MiB` pool (`max(64 MiB, min_cap)`, `2,051` slots for fragmentation-safe single-query capacity); keep `--moe-cache-mib 0` to avoid small-cache PCIe thrashing, see Section 4.5):**
```bash
./llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -c 131072 -fa on \
  -ctk q8_0 -ctv q4_0 --cpu-moe --moe-cache-mib 0 --flat-kv-pool
```

**8–12 GB GPU (e.g., RTX 3080 10 GB / 4070 12 GB — auto-sizes to `112 MiB` pool):**
```bash
./llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -c 262144 -fa on \
  -ctk q8_0 -ctv q4_0 --cpu-moe --moe-cache-mib 1920 --flat-kv-pool
```

**16–24 GB GPU (e.g., RTX 4090 / 3090 / L4 24 GB — auto-sizes to `112–224 MiB` pool):**
```bash
./llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -c 524288 -fa on \
  -ctk q8_0 -ctv q4_0 --cpu-moe --moe-cache-mib 13312 --flat-kv-pool
```

**32+ GB GPU (e.g., RTX 5090 / A100 — auto-sizes up to `224 MiB` pool, full-VRAM weights + ultra-long context):**
```bash
./llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf -c 524288 -fa on \
  -ctk q8_0 -ctv q4_0 --flat-kv-pool
```

### Step 3: Verify Your Numbers
```bash
python3 -B reproduce.py
```

### Choosing Between This Patch, `#34013`, and Stock `llama.cpp`

| Your Setup | Best Choice | Why |
|---|---|---|
| **Single NVIDIA GPU (6–24 GB) with `--cpu-moe` + `--moe-cache-mib` and/or DFlash-2 speculation** | **This patch (`--flat-kv-pool`)** | Supports multi-token DFlash-2 verification (`n_tokens > 1`) in CUDA Graphs, native `CUDA_Host` pinned memory (Windows WDDM + Linux), and reinvesting freed KV VRAM into `--moe-cache-mib`. |
| **Vulkan / AMD / Intel GPU, multi-GPU rig, or 4-bit indexer VRAM reduction (`-47%`)** | **[`llama.cpp#34013`](https://github.com/ggml-org/llama.cpp/discussions/34013)** (`feat/qsa-ram-kv`) | Ships Vulkan shaders, multi-GPU placement (`FA_GPU=auto`), and `LLAMA_QSA_IDX_TYPE=q4_0` (none of which are in our patch). |
| **Context fits easily in VRAM with plenty of free headroom** | **Stock `llama.cpp`** | Zero cold-prefill overhead (`+11%` to `+23%` faster cold first-turn reads than host-offloaded KV). |

---

## 1. Summary & Pre-Registered Pass Lines

All headline experiments were pre-registered and SHA-256 hashed in [`PLAN.md`](PLAN.md) (`sha256: 218052fbdb8c81117e5671b0b45f292c7de11105e72c03d52b21e992858dc602`) before any scored run, with multi-hardware expansion pre-registered separately in [`PLAN-ADDENDUM-MULTI-HW.md`](PLAN-ADDENDUM-MULTI-HW.md). *Note on `prompts/prompts_50.json` line-ending digests:* `PLAN.md` records the LF (`\n`) SHA-256 (`613f7a257b8c...`) computed before Windows `write_text` wrote CRLF (`\r\n`), while `evidence/paper-bench.json` records the on-disk CRLF SHA-256 (`f4997e9e1ea3...`); both represent the exact same 50 prompts byte-for-byte, and `check_claims.py` verifies both digests simultaneously.

| Pre-Registered Criterion | Target | Measured Result | Verdict |
|---|---|---|---|
| **1. VRAM Floor (all samples)** | `>= 1,024 MiB` free | `>= 1,394 MiB` (`>= 1,643 MiB` on all flat arms) | **PASS** |
| **2. 128K -> 256K KV+IDX+Pool Growth** | `<= 25.0%` of `+1,380 MiB` | `+341.25 MiB` (**`24.73%`**) | **PASS** |
| **3. 256K Decode Speed (`q8/q4` vs `q4/q4`)** | Median win + non-overlapping 95% CI | **`38.13` vs `27.87 tok/s` (`+36.8%`)**, 4/5 rounds `+8.8..+13.3`; R4 outlier `27.71` gives narrow CI overlap (`[27.71, 40.15]` vs `[23.43, 29.63]`) | **PARTIAL** (strong median win, narrow 95% CI overlap at `n=5`) |
| **4. 128K Reinvest Decode** | `>= 0.97x` `stock-128k` | **`56.22` vs `45.92 tok/s` (`+22.4%`, `1.224x`)** | **PASS** |
| **5. Step 5 Cold Prefill Recovery** | Target `>= 550 tok/s` | 128K: **`612.52`** (`same-moe`) / **`599.28`** (`reinvest`) — PASS; 256K: **`508.37 tok/s`** (`-23.0%`) — below `550` target | **PARTIAL** (128K PASS, 256K improved from `444.9` to `508.37`) |
| **6. Quality Preservation** | `15/15` content needles; 50-prompt within `<= 2` of `stock-128k` | 50-prompt: **`45/50` vs `47/50`** (`-2`, boundary PASS); Needles: `15/15` on 4/5 arms, `10/15` T1 / `15/15` T2 on `flat-256k-q8q4` (256-token budget cut off Marker 3 after verbose paragraphs) | **PARTIAL** (50-prompt & T2 needles PASS; T1 `flat-256k` truncated at 256 tok) |

---

## 2. Method

Sparse-attention hybrid models such as `Qwen4-35B-A3B` use **Query-Sparse Attention (QSA)** on their 10 full-attention layers: an on-GPU lightning indexer selects only a small top-`k` set of past KV blocks (`group = 4` tokens per block) for every decode token, while dense KV storage grows linearly with context length (`1,040 MiB` at 128K, `2,080 MiB` at 256K, `4,160 MiB` at 512K in `q8_0/q4_0`).

Our patch (`--flat-kv-pool-mib <N|auto>`, strictly off-by-default at `0`) keeps the full sparse-layer KV archive in **pinned mapped host RAM (`CUDA_Host`)** and replaces the in-VRAM KV cache with a **fixed-size three-tier GPU layout** per sparse layer:

1. **Resident Attention Sink (`64` rows):** Permanently pinned in VRAM so initial sink tokens are never evicted. Restored via `sync_sink_from_archive()` on `reset()` and `state_read()`.
2. **Resident Local Sliding Ring (`2,048` rows):** Permanently pinned in VRAM for recent context, plus collision-free per-ubatch staging rows (`stage_base`) so fragmented KV caches writing `c` and `c + local_ring_tokens` in one ubatch cannot race.
3. **Block-Granular (`group = 4`) Exact-LRU Cold GPU Pool (`N` MiB, e.g. `112 MiB` = `3,528` slots = `14,112` rows/layer):**
   - **Multi-token CUDA-Graph Decode & Speculative Verify:** `flat_kv_pool_update_fast_kernel` (and `flat_kv_pool_update_general_kernel` for contexts `> 65,536` groups / 512K+) deduplicates the union of cold blocks across all `n_tokens` in a single shared-memory pass (enabling zero-host-sync DFlash-2 3-token verification + tail `seq_rm` rollback inside CUDA Graphs).
   - **Step 5 Adaptive Multi-Group Prefill Batching:** Instead of issuing 1 pool-update + FlashAttention launch per 4-token query group (`128` launches per 512-token ubatch, which caused a `-33%` to `-36%` cold-prefill regression in our earlier prototype), `ggml_internal_flat_kv_prefill_attn` batches up to `32` consecutive query groups per union pass with safe binary-halving fallback down to `B = 1` if a batch's unique block union would exceed pool capacity.
   - **Safety & Public UX:** Pre-allocation host-RAM availability check (`GiB needed vs available`), live free-VRAM + GPU tier auto-sizing (`--flat-kv-pool`), upper-cap clamping when context is smaller than the pool, pinned-memory guard, graceful plain-English fallback on unsupported models/backends, and a single-line startup summary.

---

## 3. Hardware-Agnostic Setup, Sizing Guide & Backend Matrix

### Auto-Sizing Table (`--flat-kv-pool` / `--flat-kv-pool-mib auto`)

| GPU VRAM Tier | Auto Pool Size | Approx. GPU Pool Buffer (`q8_0/q4_0`) | Host RAM Archive (`128K / 256K / 512K`) | Recommended Use |
|---|---:|---:|---:|---|
| **<= 8 GB** (e.g. RTX 2060 6 GB, 4060 8 GB) | `64 MiB` | `~86 MiB` | `1.0 / 2.0 / 4.1 GiB` | Fit 64K–128K `q8_0/q4_0` with `--cpu-moe --moe-cache-mib 0` (leave freed VRAM as headroom; small 256–512 MiB MoE caches thrash PCIe) |
| **8–16 GB** (e.g. RTX 3080 10 GB, 4070 12 GB) | `112 MiB` | `~135 MiB` | `1.0 / 2.0 / 4.1 GiB` | Fit 128K–256K `q8_0/q4_0`, reinvest `1.1–1.9 GiB` into `--moe-cache-mib` |
| **> 16 GB** (e.g. RTX 3090/4090/L4 24 GB, 32+ GB) | `112 MiB` (`<=256K`) / `224 MiB` (`>256K`) | `~136–248 MiB` | `1.0 / 2.0 / 4.1 GiB` | Fit 256K–512K+ while freeing multi-GiB VRAM for MoE experts or larger models |

*All auto sizes clamp automatically to available free VRAM and never exceed the full context KV size.*

### Honest Backend & Platform Support Matrix

| Backend / Platform | Status | Notes |
|---|---|---|
| **CUDA (`sm_75` Turing, `sm_80`/`sm_86` Ampere, `sm_89` Ada, `sm_90` Hopper) — Windows & Linux** | **Supported** | Measured bit-exact `0.000e+00` (`CUDA 3a–3j` incl. 512K `general_kernel`) + live inference on **3 GPUs**: RTX 3080 10 GB (`sm_86` Windows), RTX 2060 6 GB (`sm_75` Linux), and NVIDIA L4 24 GB (`sm_89` Linux). Standard CMake `-DGGML_CUDA=ON`. |
| **CPU Reference (`ggml-cpu`) — Windows & Linux** | **Supported (Reference)** | Bit-exact `0.000e+00` reference path verified in CI and unit tests. |
| **Vulkan (AMD / Intel / cross-vendor)** | **Not implemented** | Compiles cleanly; passing `--flat-kv-pool` logs a clear warning and resolves `flat_kv_pool_size` to `0` to fall back to standard KV (verified by code inspection and CPU policy unit test `Test 1b`; not runtime-tested on a live Vulkan GPU). Use [`#34013`](https://github.com/ggml-org/llama.cpp/discussions/34013) for Vulkan sparse KV offload. |
| **Metal (Apple Silicon) / ROCm (AMD)** | **Not implemented / Not tested** | Resolves `flat_kv_pool_size` to `0` with a warning to fall back to standard KV (policy unit-tested in `Test 1b`; not runtime-tested on Metal/ROCm hardware). |

### Test Conditions (Headline PC Suite)

- **GPU:** NVIDIA GeForce RTX 3080 (`10,240 MiB` VRAM, `sm_86`), Driver `610.88`, CUDA `13.5`, Windows 11 (WDDM).
- **Host:** AMD Ryzen 9 5900XT 16-Core Processor, `128 GiB` (`130,993 MiB`) DDR4-2400 RAM *(note: immutable pre-registered [`PLAN.md`](PLAN.md) line 5 contains a typo listing `3900XT`; `PLAN.md` is left unmodified to preserve its pre-run SHA-256)*.
- **Model:** `Qwen4-35B-A3B-Q4_K_M` + DFlash-2 draft model (`temp=0`, `seed=42`, `enable_thinking=false` on Part A/B; standard coding template on Part C).
- **Engine Binaries:** Candidate & same-binary control `llama.cpp b13526` (`d2413ce` + Flat KV Pool, SHA-256 `303c29737b...`); live 256K control `llama.cpp b13267` (`3f66daa0c5...`).
- **Repeats & Telemetry:** `5` interleaved fresh-start repeats per arm (`25` total runs, `0` excluded, `0` thermal throttles, peak GPU temp `70–71 C`, `100%` telemetry samples `>= 1,394 MiB` free VRAM).

---

## 4. Results

### 4.1 Exact `-lv 4` GPU Buffer Audit (Measured, [evidence/step5-cuda-check.json](evidence/step5-cuda-check.json))

| Configuration | Context & KV | Host KV (`CUDA_Host`) | GPU Main KV | GPU Indexer | GPU Flat Pool | **GPU KV+IDX+Pool** | GPU Compute | Ready Free VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `flat-off-128k` (`pool=0`, `moe=1920`) | 128K `q8_0/q4_0` | `0.00 MiB` | `1,040.00 MiB` | `340.00 MiB` | `0.00 MiB` | **`1,380.00 MiB`** | `498.64 MiB` | `1,634 MiB` |
| `flat-128k` (`pool=112`, `moe=2560`) | 128K `q8_0/q4_0` | `1,040.00 MiB` | `0.00 MiB` | `340.00 MiB` | `134.66 MiB` | **`474.66 MiB`** | `266.64 MiB` | `2,132 MiB` |
| Standard 256K `q8_0/q4_0` *(calculated 2x)* | 256K `q8_0/q4_0` | `0.00 MiB` | `2,080.00 MiB`\* | `680.00 MiB`\* | `0.00 MiB` | **`2,760.00 MiB`**\* | — | OOM w/ `moe=1920` |
| `flat-256k` (`pool=112`, `moe=1920`) | 256K `q8_0/q4_0` | `2,080.00 MiB` | `0.00 MiB` | `680.00 MiB` | `135.91 MiB` | **`815.91 MiB`** | `410.64 MiB` | `2,288 MiB` |

- **128K -> 256K GPU KV+IDX+Pool growth:** `474.66 -> 815.91 MiB` = **`+341.25 MiB` (`24.73%`** of standard `+1,380.00 MiB`). The GPU flat pool itself grew by only **`+1.25 MiB`** (`134.66 -> 135.91 MiB`); the remaining `+340.00 MiB` is the unquantized `q8_0` lightning indexer (which `#34013` showed can be cut `-47%` via 4-bit indexer quantization).

### 4.2 Part A — Interleaved Long-Context Throughput & VRAM (Measured, `n=5`, [evidence/paper-bench.json](evidence/paper-bench.json))

![Cold Prefill Speed Comparison](charts/prefill_speed.svg)

| Arm (`b13526` unless noted) | Prompt Tok | Cold Prefill med (IQR) [95% CI] | Turn-1 Decode med (IQR) [95% CI] | Turn-2 Cached Decode med | Min Free VRAM | Needles (T1 / T2) |
|---|---:|---:|---:|---:|---:|---:|
| `stock-128k` (`pool=0`, `moe=1920`) | 109,609 | **`685.75 tok/s`** (226.80) `[425.73, 694.60]` | **`45.92 tok/s`** (3.23) `[44.18, 50.69]` | `50.29 tok/s` (`5.91 s`) | `1,394 MiB` | `15/15` / `15/15` |
| `flat-128k-same-moe` (`pool=112`, `moe=1920`) | 109,609 | **`612.52 tok/s`** (15.93) `[439.12, 631.77]` | **`47.11 tok/s`** (4.11) `[37.59, 49.70]` | `54.03 tok/s` (`5.50 s`) | `2,232 MiB` | `15/15` / `15/15` |
| `flat-128k-reinvest` (`pool=112`, `moe=2560`) | 109,609 | **`599.28 tok/s`** (8.82) `[580.34, 605.82]` | **`56.22 tok/s`** (5.81) `[50.19, 58.73]` | `63.91 tok/s` (`4.80 s`) | `1,643 MiB` | `15/15` / `15/15` |
| `live-256k-q4` (`b13267`, `q4/q4`, `moe=768`) | 194,123 | **`660.35 tok/s`** (72.15) `[639.01, 742.28]` | **`27.87 tok/s`** (0.21) `[23.43, 29.63]` | `30.94 tok/s` (`9.35 s`) | `1,730 MiB` | `15/15` / `15/15` |
| `flat-256k-q8q4` (`pool=112`, `q8/q4`, `moe=1920`) | 194,123 | **`508.37 tok/s`** (103.34) `[438.29, 606.92]` | **`38.13 tok/s`** (1.57) `[27.71, 40.15]` | `39.99 tok/s` (`7.24 s`) | `1,997 MiB` | `10/15`\* / `15/15` |

*\*Why `flat-256k-q8q4` Turn 1 scored `10/15` while Turn 2 scored `15/15`: on all 5 deterministic repeats (identical SHA-256), `flat-256k-q8q4` interleaved a full paragraph analysis after Marker 1 and Marker 2, hitting `max_tokens=256` before printing Marker 3. On Turn 2 (`cache_prompt=true`), when asked to list all 3 markers first, it reproduced all 3 markers verbatim (`15/15`), proving Marker 3 was intact in the flat KV archive.*

### 4.3 Part B & C — Quality & Output Parity on 50 Fresh Public Prompts + 5 Coding Tasks

Every Part B prompt ran under a shared ~7.5K-token *Frankenstein* prefix (`>3.5x` the `2,112`-token resident sink+ring) so cold-pool reads from `CUDA_Host` RAM fired on every prompt ([prompts/prompts_50.json](prompts/prompts_50.json), [prompts/datasets_manifest.json](prompts/datasets_manifest.json)).

| Arm | 50-Prompt Total | GSM8K (20) | HumanEval (15) | ARC-Challenge (15) | 5-Task Coding | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `stock-128k` (`pool=0`, `moe=1920`) | **`47/50`** | `20/20` | `13/15` | `14/15` | `2/5` (`intervals`, `bug`) | `1,419 MiB` |
| `flat-128k-reinvest` (`pool=112`, `moe=2560`) | **`45/50`** | `19/20` | `14/15` | `12/15` | `3/5` (`intervals`, `lru`, `bug`) | `1,779 MiB` |
| `live-256k-q4` (`b13267`, `q4/q4`, `moe=768`) | **`48/50`** | `20/20` | `13/15` | `15/15` | `4/5` (`intervals`, `lru`, `csv`, `bug`) | `1,843 MiB` |
| `flat-256k-q8q4` (`pool=112`, `q8/q4`, `moe=1920`) | **`45/50`** | `19/20` | `14/15` | `12/15` | `3/5` (`intervals`, `lru`, `bug`) | `2,063 MiB` |

**Output Parity & Diff Breakdown ([full 36 + 38 diff table in `evidence/PARITY-DIFFS.md`](evidence/PARITY-DIFFS.md)):**
- **`flat-128k-reinvest` vs `flat-256k-q8q4`:** **`50/50` (`100%`) exact byte-for-byte match** and `50/50` identical grades, confirming deterministic flat-pool execution across 128K and 256K contexts.
- **`stock-128k` vs `flat-128k-reinvest` (`14/50` exact byte match, `36/50` differing replies — all `36` tabulated in [`evidence/PARITY-DIFFS.md`](evidence/PARITY-DIFFS.md)):** *Hypothesis (not isolated by a matched same-MoE Part B ablation, since `flat-128k-reinvest` also changes `--moe-cache-mib` from `1920` to `2560 MiB` alongside enabling the flat pool):* floating-point reduction-order differences across the GPU/CPU MoE split and pooled FlashAttention row order likely drive the phrasing/length shifts across the `36` differing replies:
  - **`30/36` `BOTH_PASS`:** Both arms produced the exact same graded answer or passed all HumanEval unit tests (automated grader equivalence verified; prose-style differences within `BOTH_PASS` replies were not manually scored for stylistic preference).
  - **`2/36` `BOTH_FAIL` (inspected by eye):** Both arms failed for the same root cause — `humaneval_10` (both omitted helper `is_palindrome` -> `NameError`) and `arc_04` (both hit `max_tokens=512` before printing `FINAL_ANSWER`).
  - **`4/36` `FLIP` (all 4 inspected by eye):**
    - `gsm8k_08` (`stock PASS -> flat FAIL`): flat computed the exact right intermediate numbers (`180` and `135`) with slightly longer LaTeX and hit `max_tokens=512` 1 line before printing `= 45`.
    - `arc_05` (`stock PASS -> flat FAIL`): flat derived the right biological category (`transmissible cancer / cell-cycle`) and hit `max_tokens=512` 1 sentence before `FINAL_ANSWER: B`.
    - `humaneval_09` (`stock FAIL -> flat PASS`): flat fixed the empty-list `IndexError` (`current_max = None` instead of `numbers[0]`).
    - `arc_11` (`stock PASS -> flat FAIL`): genuine answer flip (`A` -> `C`) under greedy decoding.
- **`live-256k-q4` vs `flat-256k-q8q4` (`12/50` exact byte match, `38/50` differing replies — all `38` tabulated in [`evidence/PARITY-DIFFS.md`](evidence/PARITY-DIFFS.md)):** **`32/38` `BOTH_PASS`** (identical automated grade), **`1/38` `BOTH_FAIL`** (`humaneval_10`, same `NameError`), and **`5/38` `FLIP`** (the same 4 flips above plus `arc_04`, where `live-256k-q4` finished in `354` tokens -> `D` while both `stock-128k` and `flat-256k-q8q4` hit `max_tokens=512`).

### 4.4 Real-CUDA Kernel Correctness Across 3 Architectures (`evidence/step5-cuda-check.json`, `rtx2060-sm75.json`, `l4-sm89-512k.json`)

- **CPU reference (`test-flat-kv-pool`)** and **real-CUDA (`test-flat-kv-pool-cuda`) on `sm_86` (RTX 3080 Windows), `sm_75` (RTX 2060 Linux), and `sm_89` (NVIDIA L4 Linux)**: **`max_abs_diff = 0.000e+00`** across prefill (`3a`), decode (`3b`), DFlash-2 3-token verify & tail rollback (`3c`), cold-slot overwrite (`3d`), byte-exact 107-cell `CUDA_Host` archive (`3e`), post-`state_read` `sync_sink_from_archive()` (`3f`), fragmented ring-collision ubatch (`3g`), Step 5 multi-group prefill union batch (`3h`), Step 5 overflow-halving fallback `B=8->4->2->1->2` (`3i`), and **`CUDA 3j-1/2/3` (`flat_kv_pool_update_general_kernel` for `>65,536` groups / 512K+, attending group `65536` in prefill union, overflow halving, and single-token decode)**.
- **Negative fault injection (`CUDA 3f-neg`):** Poisoning GPU sink without `sync_sink_from_archive()` diverged immediately (`max_abs_diff = 1.876e+03`) on all 3 GPUs.

### 4.5 Multi-Hardware Verification (`sm_75` 6 GB Linux & `sm_89` 24 GB Linux 256K/512K, `n=1` per arm)

Pre-registered in [`PLAN-ADDENDUM-MULTI-HW.md`](PLAN-ADDENDUM-MULTI-HW.md). Both Linux GPUs compiled cleanly from pinned `llama.cpp` (`d2413ce`) + patch revision `5a891ee53d...` via standard CMake, passed CPU + real-CUDA `3a–3j` (`0.000e+00`), and ran live `Qwen4-35B-A3B Q4_K_M` (`q8_0/q4_0`) with `--flat-kv-pool-mib auto`.

**Patch & Binary Provenance (Exact Versions Measured vs Shipped):**

| Artifact / Revision | Exact Fingerprint | Verified On | Notes / What Changed After |
|---|---|---|---|
| **RTX 3080 5-repeat + 50-prompt + 5-coding binary** | `llama-server.exe` SHA-256 `303c29737b...` (`b13526` + Step 5 Flat KV Pool); `live-256k-q4` `b13267` `3f66daa0c5...` | RTX 3080 10 GB (`sm_86`, Windows 11) | Headline Part A (`n=5`), Part B (`50`), Part C (`5`), and `-lv 4` buffer audits |
| **Universal Step 5b patch (Linux GPU runs)** | `flat-kv-pool-b13526.patch` rev `5a891ee53d83693a...` (`188,412 B`, `--flat-kv-pool-mib auto`, `CUDA 3j`) | RTX 2060 6 GB (`sm_75` Linux), NVIDIA L4 24 GB (`sm_89` Linux), RTX 3080 (`sm_86` Windows `CUDA 3a–3j`) | All 3 GPU architectures passed `CUDA 3a–3j` (`0.000e+00`) and all 9 Linux GPU arms below |
| **Shipped patch in this repo (current)** | [`patches/flat-kv-pool-b13526.patch`](patches/flat-kv-pool-b13526.patch) SHA-256 `4f75ac2cf101798c...` (`253,586 B`) | MSVC 18 + CUDA 13.5 (`llama-server`, `llama-completion`, `test-flat-kv-pool.exe` `Test 1`/`1b`/`1c`/`3a–3i-inv`, `test-flat-kv-pool-cuda.exe` RTX 3080 `CUDA 3a–3j` `0.000e+00`, and `ctest` no-GPU `SKIP` exit `77`) + clean `d2413ce` `git apply` | Adds `tests/test-flat-kv-pool-cuda.cpp` + CTest no-GPU skip (`exit 77`), resolves unsupported-backend fallback before FA/`kv_rows` guards, reserves worst-case fragmented single-query capacity (`min_cap = indexer_top_k + group_size - 1`, failing explicitly instead of silently dropping history on single-step overflow, while keeping contiguous caches on the exact benchmarked path), and disables KV cache shifting (`get_can_shift() == false`, rejecting Self-Extend `--grp-attn-n > 1` at startup and aborting non-noop `seq_add`/`seq_div`) while pooling is enabled. Linux `sm_75`/`sm_89` GPU runs and live Vulkan/Metal contexts have **not** been rerun on `4f75ac2cf1...`. |

| Hardware / OS | Arm | Context | Pool Arg -> Resolved (GPU Buf) | MoE Cache | Prompt Tok | Cold Prefill | Decode | Min Free VRAM | Needles |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **RTX 2060 6 GB** (`sm_75`, Linux, Driver `615.78.08`) | `hb-stock-64k` | 64K | `0` (`520.00 MiB` GPU KV) | `0 MiB` | 25,302 | `230.04 tok/s` | `21.74 tok/s` | `1,874 MiB` | `3/3` |
| **RTX 2060 6 GB** (`sm_75`, Linux) | `hb-flat-auto-64k-same-moe` | 64K | `auto -> 64 MiB` (`85.82 MiB`) | `0 MiB` | 25,317 | `220.83 tok/s` (`-4.0%`) | **`22.54 tok/s`** (`+3.7%`) | **`2,396 MiB`** (`+522`) | `3/3` |
| **RTX 2060 6 GB** (`sm_75`, Linux) | `hb-flat-auto-64k-reinvest` | 64K | `auto -> 64 MiB` (`85.82 MiB`) | `512 MiB` | 25,311 | `223.61 tok/s` (`-2.8%`) | `11.70 tok/s` (`-46.2%`)\* | `1,860 MiB` | `3/3` |
| **RTX 2060 6 GB** (`sm_75`, Linux) | `hb-flat-auto-128k` | 128K | `auto -> 64 MiB` (`86.44 MiB`) | `256 MiB` | 49,525 | `212.39 tok/s` | `9.57 tok/s`\* | **`1,928 MiB`** | `3/3` |
| **NVIDIA L4 24 GB** (`sm_89`, Linux, CUDA `13.0`, Driver `580.82.07`) | `l4-stock-256k` | 256K | `0` (`2,080.00 MiB` GPU KV) | `12,288 MiB` | 98,656 | `204.45 tok/s` | `32.14 tok/s` | `3,742 MiB` | `3/3` |
| **NVIDIA L4 24 GB** (`sm_89`, Linux) | `l4-flat-auto-256k-same-moe` | 256K | `auto -> 112 MiB` (`135.91 MiB`) | `12,288 MiB` | 98,671 | `196.91 tok/s` (`-3.7%`) | **`37.64 tok/s`** (`+17.1%`) | **`6,050 MiB`** (`+2,308`) | `3/3` |
| **NVIDIA L4 24 GB** (`sm_89`, Linux) | `l4-flat-auto-256k-reinvest` | 256K | `auto -> 112 MiB` (`135.91 MiB`) | `14,336 MiB` | 98,665 | `195.97 tok/s` (`-4.1%`) | **`37.56 tok/s`** (`+16.9%`) | **`4,002 MiB`** (`+260`) | `3/3` |
| **NVIDIA L4 24 GB** (`sm_89`, Linux) | `l4-stock-512k` | 512K | `0` (`4,160.00 MiB` GPU KV) | `9,216 MiB` | 62,798\*\* | `189.44 tok/s` | `33.89 tok/s` | `3,478 MiB` | `3/3` |
| **NVIDIA L4 24 GB** (`sm_89`, Linux) | `l4-flat-auto-512k-reinvest` | 512K | `auto -> 224 MiB` (`250.95 MiB`, `general_kernel`) | `13,312 MiB` | 62,807\*\* | `183.50 tok/s` (`-3.1%`) | `21.63 tok/s` (`-36.2%`)\*\*\* | **`4,016 MiB`** (`+538`) | `3/3` |

- **\*6 GB small-MoE-cache finding (`n=1`):** With `17.8 GiB` of MoE experts in host RAM, enabling `--moe-cache-mib 256..512` (`<3%` of expert weights) on a 6 GB Turing card thrashes PCIe and cuts decode roughly in half (`11.70` at 64K `moe=512` and `9.57 tok/s` at 128K `moe=256` vs `22.54 tok/s` at 64K `moe=0`). Separately:
  - **64K with `--moe-cache-mib 0` (`hb-flat-auto-64k-same-moe` vs `hb-stock-64k`):** `--flat-kv-pool` delivers faster decode (`+3.7%`, `22.54` vs `21.74 tok/s`) and more free VRAM (`+522 MiB`, `2,396` vs `1,874 MiB`) with a `-4.0%` cold prefill decline (`220.83` vs `230.04 tok/s`).
  - **128K with `--moe-cache-mib 256` (`hb-flat-auto-128k`):** Proves 128K `q8_0/q4_0` fits cleanly on a 6 GB GPU (`1,928 MiB` free VRAM, `3/3` needles, only `+0.62 MiB` GPU pool growth from 64K -> 128K: `85.82 -> 86.44 MiB`), while showing the `9.57 tok/s` PCIe thrashing penalty of `--moe-cache-mib 256` (a 128K `--moe-cache-mib 0` run was not separately recorded).
- **\*\*512K prompt-length addendum deviation:** `PLAN-ADDENDUM-MULTI-HW.md` estimated ~270K fresh prompt tokens for the 512K arms; the initial longer-prompt attempt dropped the HTTP connection (`RemoteDisconnected`), so the completed 512K pair ran at `62,798` / `62,807` tokens (`n=1`). Bit-exact attention past group `65,536` (`>262K` tokens) is proven in `CUDA 3j-1/2/3` (`0.000e+00`), while live `>262K`-token prompt throughput remains future work.
- **\*\*\*512K measured configuration decode regression (`-36.2%`, `n=1`):** At `ctx=524,288` (`131,072 > 65,536` groups, `n=1` per arm), the measured configuration-to-configuration pair (`l4-flat-auto-512k-reinvest` with `pool=224 MiB, moe=13,312 MiB` vs `l4-stock-512k` with `pool=0, moe=9,216 MiB`) saved `~3,909 MiB` GPU KV (`4,160 -> 250.95 MiB`, plus compute buffer `1,362.64 -> 586.77 MiB`, yielding `+538 MiB` more free VRAM even with `+4,096 MiB` extra MoE cache), **but** decode was `-36.2%` slower (`21.63` vs `33.89 tok/s`, `+16.7 ms/tok`; `ubatch <= 8` MoE hit rate was `92.04%` vs `91.90%`). Because this single-run pair changes pool mode, MoE cache size (`9,216 -> 13,312 MiB`), and the update kernel (`flat_kv_pool_update_general_kernel` across `7,057` slots/layer x 10 layers for `>65,536` groups) simultaneously, `general_kernel` is a possible contributor rather than an isolated causal proof. Controlled same-MoE 512K profiling and optimizing `general_kernel` (or extending `fast_kernel` to 131K groups) are explicit open work items.

---

## 5. What Each Part Adds (Same-Binary Ablation)

Comparing strictly on the **same `b13526` binary**, same 109,609-token *Moby-Dick* prompt, and same `q8_0/q4_0` KV:

| Step / Component | Prefill med | Decode med | Turn-2 Cached | Min Free VRAM | What It Proves |
|---|---:|---:|---:|---:|---|
| 1. `stock-128k` (`pool=0`, `moe=1920`) | `685.75 tok/s` | `45.92 tok/s` | `50.29 tok/s` | `1,394 MiB` | In-VRAM baseline |
| 2. `+ Flat KV Pool` (`flat-128k-same-moe`, `pool=112`, `moe=1920`) | `612.52 tok/s` (`-10.7%`) | `47.11 tok/s` (`+2.6%`) | `54.03 tok/s` (`+7.4%`) | `2,232 MiB` (**`+838 MiB`**) | Pool itself costs **0% decode** (`+2.6%` slight win from smaller VRAM working set), frees `+838 MiB` peak VRAM, and pays `-10.7%` cold prefill after Step 5 batching (recovered from `-33.2%` before Step 5) |
| 3. `+ Reinvest Freed VRAM` (`flat-128k-reinvest`, `pool=112`, `moe=2560`) | `599.28 tok/s` (`-12.6%`) | `56.22 tok/s` (**`+22.4%`**) | `63.91 tok/s` (**`+27.1%`**) | `1,643 MiB` (`+249 MiB`) | Reinvesting freed KV VRAM into GPU MoE expert cache turns KV offload into a **`+22.4%` net decode speedup** while still leaving `+249 MiB` more free VRAM than stock |

---

## 6. Limits & Negative Results

1. **Cold prefill remains slower than in-VRAM KV:** Step 5 multi-group batching recovered most of the `-33.2%` / `-36.4%` prototype slowdown, bringing 128K to `-10.7%` / `-12.6%` (`612.52` / `599.28` vs `685.75 tok/s`) and 256K to `-23.0%` (`508.37` vs `660.35 tok/s`, below our `550 tok/s` stretch target). Workloads dominated by uncached single-turn reads over short outputs should weigh cold-read wall time (`187.51 s` vs `165.32 s` at 128K; `388.63 s` vs `302.74 s` at 256K) against decode gains.
2. **256K 95% CI tail overlap on `n=5`:** Although `flat-256k-q8q4` beat `live-256k-q4` by `+36.8%` median (`38.13` vs `27.87 tok/s`) and won 4/5 interleaved rounds by `+8.8` to `+13.3 tok/s`, Round 4 dipped to `27.71 tok/s`, causing a narrow bootstrap 95% CI overlap (`[27.71, 40.15]` vs `[23.43, 29.63]`).
3. **Coding parity hypothesis NOT confirmed:** Upgrading 256K KV keys from `q4_0` to `q8_0` did **not** fix the `duration` coding task (failed on all 4 arms), and `flat-256k-q8q4` scored `3/5` vs `live-256k-q4` `4/5` (`csv` truncated at `max_tokens`).
4. **No head-to-head run against `#34013` on our host:** See [`PRIOR-ART.md`](PRIOR-ART.md) Section 3 for why `#34013` is cited with clearly labeled author-reported numbers rather than executed natively on Windows WDDM alongside DFlash-2 (`#34013`'s zero-split GPU-LRU handles `n_tokens == 1` only and reports `cudaHostRegister` limits under WSL2).
5. **Indexer VRAM still scales linearly (`+340 MiB` per 128K):** Combining this patch with 4-bit indexer quantization (as demonstrated in `#34013`) is a natural next step to halve indexer growth to `+170 MiB` per 128K.
6. **512K measured configuration decode regression (`-36.2%` on L4 24 GB, `n=1`):** While `ctx=524,288` passes bit-exact `CUDA 3j` (`0.000e+00`) and `l4-flat-auto-512k-reinvest` saves `~3,909 MiB` KV VRAM (`-4,685 MiB` incl. compute) vs `l4-stock-512k`, this measured configuration-to-configuration pair dropped decode from `33.89` to `21.63 tok/s` (`+16.7 ms/tok`) compared to `+17.1%` gain at 256K. Because the 512K pair changes pool mode, MoE cache (`9,216 -> 13,312 MiB`), and the `>65,536`-group `general_kernel` path together, `general_kernel` is a possible contributor rather than an isolated cause; users seeking maximum decode speed today should stay at `<=256K` (`fast_kernel`) until controlled 512K profiling and `general_kernel` optimization are done.
7. **Small MoE caches (`<=512 MiB`) thrash PCIe on 6 GB cards:** On RTX 2060 6 GB (`Qwen4-35B-A3B`, `17.8 GiB` experts), reinvesting freed VRAM into `--moe-cache-mib 256..512` dropped decode to `9.57–11.70 tok/s` vs `22.54 tok/s` with `--moe-cache-mib 0`. VRAM reinvestment wins on 10–24 GB cards where `--moe-cache-mib` reaches `>=1,920 MiB`, not on 6 GB cards.
8. **Hardware/model scope:** Headline 5-repeat + 50-prompt + 5-coding results cover `RTX 3080 10 GB` (`sm_86` Windows) + `Qwen4-35B-A3B Q4_K_M`; `RTX 2060 6 GB` (`sm_75` Linux) and `NVIDIA L4 24 GB` (`sm_89` Linux) are `n=1` multi-architecture confirmation runs on the same model (and the L4 512K pair ran at `62.8K` prompt tokens rather than the ~270K estimated in the addendum). Backends outside CUDA (`sm_75+`) and `ggml-cpu` are untested and fall back to standard KV.

---

## 7. Related Work & Credits

We do **not** claim to be the first to offload QSA sparse KV caches to host RAM with a GPU LRU cache in `llama.cpp`. Full primary-source audit and commit links are in [`PRIOR-ART.md`](PRIOR-ART.md):

- **[`ggml-org/llama.cpp` Discussion #34013](https://github.com/ggml-org/llama.cpp/discussions/34013)** (`@Tsukabe-Admin`, branch `feat/qsa-ram-kv`, Dec 7, 2026): Runnable CUDA + **Vulkan** + **multi-GPU** host-RAM QSA KV with 8,192-row second-chance clock GPU-LRU and **4-bit indexer quant (`-47.1%` indexer VRAM)**. Author-reported on 2x RTX 2080 Ti (22 GiB, `IQ3_XXS`, single-token decode): `986.3 PP / 67.46 TG` at 512K (`54.00 TG` @ 214K) vs stock `386.6 PP / 47.06 TG`.
- **[`ggml-org/llama.cpp` PR #35869](https://github.com/ggml-org/llama.cpp/pull/35869)** (building on merged **[#34174](https://github.com/ggml-org/llama.cpp/pull/34174)** and **[#35384](https://github.com/ggml-org/llama.cpp/pull/35384)**, `@am17an`, Dec 21–28, 2026): Compact 32-way warp-managed GPU LRU row cache over pinned/file-backed sparse KV (single-token decode, matching K/V types; author-reported on RTX PRO 6000 Blackwell: `134.07 -> 176.99 tok/s` at 8,192 rows).
- **[`ggml-org/llama.cpp` PR #33774](https://github.com/ggml-org/llama.cpp/pull/33774)** (`@MacarPeng`, Dec 5, 2026): Host-mapped sparse KV with coalesced PCIe gather and `-cti` asymmetric indexer quant.
- **[`ggml-org/llama.cpp` PR #33682](https://github.com/ggml-org/llama.cpp/pull/33682)** (`@milescoviello`, merged Dec 7, 2026), **[#33776](https://github.com/ggml-org/llama.cpp/issues/33776)** / **[#34075](https://github.com/ggml-org/llama.cpp/pull/34075)**, and **[#34959](https://github.com/ggml-org/llama.cpp/pull/34959)**: Upstream sparse FlashAttention kernels and prefill optimizations.
- **Academic & Community Foundations:** *HiSparse* ([arXiv:2608.07009](https://arxiv.org/abs/2608.07009)), *FlatCake* ([arXiv:2610.38355](https://arxiv.org/abs/2610.38355)), *SamKV* ([arXiv:2508.11661](https://arxiv.org/abs/2508.11661)), [SparseEngine](https://github.com/CURRENTF/SparseEngine), and Dec 2026 community "Flat Inference" analyses by [`@whyarethis`](https://x.com/whyarethis/status/2136571946267799797), [`@SFourdrinier`](https://x.com/sfourdrinier/status/2136633282938953934), and [`@ChezRD`](https://x.com/ChezRD/status/2136603979542864371).

---

## 8. Reproduce Everything

1. **Offline audit — verify pre-registered plans, patch & prompt SHA-256s, independent per-record sums, every README table cell, all 3 SVG chart geometries, benchmark graders, and privacy hygiene (one command):**
   ```bash
   python3 -B reproduce.py
   ```
2. **Verify clean patch apply on pinned `llama.cpp` (`d2413ce`):**
   ```bash
   git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git llama-clean
   git -C llama-clean checkout d2413cefa0463c8ca4750225398f711067d46bd1
   python3 -B reproduce.py --check-patch ./llama-clean
   ```
3. **Run live end-to-end speed, needle & 50-prompt public quality reproduction on your own GPU (`scripts/run_benchmark.py`):**

   **10 GB GPU — 128K Headline Configuration (`stock-128k` vs `flat-128k-reinvest`, matching Section 4.2):**
   ```bash
   python3 -B reproduce.py --run-bench \
     --server ./llama.cpp-flat-kv/build/bin/llama-server \
     --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
     --draft-model /path/to/dflash2-Qwen4-35B-A3B-Q4_K_M-attn_input.gguf \
     --draft-ctk q8_0 --draft-ctv q4_0 --draft-n-max 2 --draft-n-ubatch 32 \
     --ctx 131072 --pool-mib 112 --moe-stock 1920 --moe-flat 2560 \
     --ctk q8_0 --ctv q4_0 --threads 4 --threads-batch 8 --ubatch 512 \
     --target-chars 430000 --repeats 5 --part-b --out repro_128k.json
   ```
   *(For the same-MoE ablation `flat-128k-same-moe`, change `--moe-flat 2560` to `--moe-flat 1920`.)*

   **10 GB GPU — 256K Comparable Rerun (same `b13526` binary, `stock` vs `flat-256k-q8q4`):**
   ```bash
   python3 -B reproduce.py --run-bench \
     --server ./llama.cpp-flat-kv/build/bin/llama-server \
     --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
     --draft-model /path/to/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf \
     --draft-ctk q8_0 --draft-ctv q8_0 --draft-n-max 2 --draft-n-ubatch 32 \
     --ctx 262144 --pool-mib 112 --moe-stock 768 --moe-flat 1920 \
     --ctk q8_0 --ctv q4_0 --threads 4 --threads-batch 8 --ubatch 512 \
     --target-chars 775000 --repeats 5 --part-b --out repro_256k.json
   ```

   **6 GB GPU (`--moe-stock 0 --moe-flat 0`) or 24 GB GPU (`--moe-stock 12288 --moe-flat 14336`) comparable rerun:**
   ```bash
   # 6 GB (64K):
   python3 -B reproduce.py --run-bench --server ./llama.cpp-flat-kv/build/bin/llama-server \
     --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
     --ctx 65536 --pool-mib auto --moe-stock 0 --moe-flat 0 --target-chars 100000 --repeats 1 --out repro_6gb.json
   # 24 GB (256K):
   python3 -B reproduce.py --run-bench --server ./llama.cpp-flat-kv/build/bin/llama-server \
     --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
     --ctx 262144 --pool-mib auto --moe-stock 12288 --moe-flat 14336 --target-chars 400000 --repeats 1 --out repro_24gb.json
   ```

   *Scope & Security Notes:* `scripts/run_benchmark.py` downloads and SHA-256-verifies the pinned public-domain Gutenberg texts listed in [`prompts/datasets_manifest.json`](prompts/datasets_manifest.json), runs interleaved fresh-start `stock` vs `flat` Part A with `nvidia-smi` telemetry + `3/3` content needles, and evaluates all 50 pinned public prompts in [`prompts/prompts_50.json`](prompts/prompts_50.json) under the ~7.5K-token Frankenstein prefix. **Independent comparable rerun vs recorded experiment:** `run_benchmark.py` compares same-binary `stock` vs `flat` cleanly on your own hardware/binary (matching our 128K `b13526` arms directly; for 256K, our recorded `live-256k-q4` control used the older `b13267` binary with `q4_0/q4_0`, and Part C's 5-task JavaScript coding parity check used a separate Node harness not bundled here). **Security:** model-generated HumanEval code is NEVER executed directly on the host OS — `--part-b` requires Docker to run HumanEval inside an isolated, network-free, read-only, non-root `python:3.12-slim` container with zero host mounts, an in-container `timeout -k 2 10` limit, and explicit `docker rm -f` cleanup (`--humaneval-sandbox docker`, default), or pass `--humaneval-sandbox skip` to grade GSM8K + ARC-Challenge without executing generated code.
4. **Run the 12-case planted-bug mutation audit (proves our verifier catches tampered headlines, table cells, chart bar widths, per-prompt flags, prompt files, CUDA test lines, plans, and patches):**
   ```bash
   python3 -B scripts/run_mutation_audit.py
   ```
   See [`MUTATION-AUDIT.md`](MUTATION-AUDIT.md) for the recorded results.
5. **Rebuild all summary stats and SVG charts directly from raw evidence:**
   ```bash
   python3 -B scripts/build_report.py && python3 -B check_claims.py
   ```

---

## 9. References, Evidence Files & Licenses

- **Raw Evidence:** [`evidence/paper-bench.json`](evidence/paper-bench.json) (5-repeat RTX 3080 Part A + 50-prompt Part B + 5-task Part C), [`evidence/step5-cuda-check.json`](evidence/step5-cuda-check.json) (RTX 3080 real-CUDA `3a–3j` unit tests + `-lv 4` buffer audits), [`evidence/rtx2060-sm75.json`](evidence/rtx2060-sm75.json) (RTX 2060 6 GB `sm_75` Linux `3a–3j` + 64K/128K auto-size), [`evidence/l4-sm89-512k.json`](evidence/l4-sm89-512k.json) (NVIDIA L4 24 GB `sm_89` Linux CPU+CUDA `3a–3j` + 256K/512K auto-size), [`evidence/summary_metrics.json`](evidence/summary_metrics.json) (auto-computed).
- **Pre-Registration & Audit:** [`PLAN.md`](PLAN.md) ([`PLAN.sha256`](PLAN.sha256)), [`PLAN-ADDENDUM-MULTI-HW.md`](PLAN-ADDENDUM-MULTI-HW.md) ([`.sha256`](PLAN-ADDENDUM-MULTI-HW.sha256)), [`PRIOR-ART.md`](PRIOR-ART.md), [`MUTATION-AUDIT.md`](MUTATION-AUDIT.md).
- **Public Prompt Licenses:** `openai/grade-school-math` (MIT), `openai/human-eval` (MIT), `allenai/ai2_arc` (CC-BY-SA-4.0), Project Gutenberg #2701 / #1342 / #84 (Public Domain) — pinned SHA-256 digests in [`prompts/datasets_manifest.json`](prompts/datasets_manifest.json).
- **Repository Licensing:**
  - `patches/flat-kv-pool-b13526.patch` (derivative of `ggml-org/llama.cpp`): **MIT License** ([`patches/LICENSE-MIT`](patches/LICENSE-MIT)).
  - `prompts/prompts_50.json` (combined third-party benchmark prompt file): excluded from MITNC-1.1; because it combines MIT-licensed GSM8K/HumanEval excerpts with CC-BY-SA-4.0-licensed ARC-Challenge adaptations in one file, the combined file as a whole is redistributed under **CC-BY-SA-4.0** (while upstream GSM8K/HumanEval remain MIT — see [`prompts/NOTICE.md`](prompts/NOTICE.md)).
  - Standalone benchmark harness, audit scripts, and write-up authored for this repository: **MIT + No Capture License (MITNC-1.1)** ([`LICENSE`](LICENSE), source-available; not OSI open source).

### Changelog
- **2026-12-29 (v1.1 draft):** Folded completed multi-hardware Linux verification (`RTX 2060 6 GB sm_75` and `NVIDIA L4 24 GB sm_89` 256K/512K, plus `CUDA 3j` `general_kernel` `0.000e+00` across all 3 GPUs), added Section 4.5, updated 6 GB Quick Start to `--moe-cache-mib 0`, and documented the honest 512K `general_kernel` (`-36.2%` decode) and 6 GB small-MoE-cache thrashing limits.
- **2026-12-29 (v1.0 draft):** Initial research-paper draft from pre-registered 5-repeat RTX 3080 suite (`PLAN.md` `218052fb`), replacing earlier 1-run Step 3 prototype figures (`42.61` -> `38.13 tok/s` 256K median; `60.33` -> `56.22 tok/s` 128K median; `444.9–459.2` -> `508.37–612.52 tok/s` cold prefill after Step 5 batching).
