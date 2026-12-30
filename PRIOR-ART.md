# Flat Inference (`--flat-kv-pool-mib`) — Primary-Source Prior-Art & Rival Audit

**Date:** 2026-12-29
**Scope:** Primary-source verification of existing sparse KV offloading, GPU working-set caching, and flat-KV research in `ggml-org/llama.cpp`, community posts, and peer-reviewed/preprint literature prior to publishing our `b13526` `--flat-kv-pool-mib` branch.

---

## 1. Executive Summary

We do **not** claim to be the first to place Qwen4 QSA sparse KV caches in host RAM with a bounded GPU LRU cache in `llama.cpp`. Primary-source inspection of `ggml-org/llama.cpp` shows **four directly related public efforts** published in December 2026 alone, plus foundational academic papers (`HiSparse`, `FlatCake`, `SamKV`, `SparseEngine`) and community equation sheets (`@whyarethis`, `@SFourdrinier`, `@ChezRD`):

| Prior Work | Date | Source / Commit | Core Mechanism | What It Covers That Ours Does Not | What Ours Adds / Differs On |
|---|---|---|---|---|---|
| **`ggml-org/llama.cpp` PR `#33774`** (`@MacarPeng`, open) | 2026-12-05 (upd. 12-18) | [PR #33774](https://github.com/ggml-org/llama.cpp/pull/33774) (`786dc78b`) | `--kv-offload-sparse` + `-cti` (`--cache-type-idx`): host-mapped `CUDA<dev>_Mapped` main KV + 1x coalesced PCIe gather into ~2 MiB transient scratch per step (no persistent GPU LRU) | Asymmetric indexer quant (`-cti`); transient F16 prefill tile compaction | Persistent block-granular GPU LRU cache across steps (avoids re-fetching ~85–95% reused cold blocks over PCIe) + multi-token DFlash-2 verify union |
| **`ggml-org/llama.cpp` PR `#33682`** (`@milescoviello`, **merged**) | 2026-12-04 (merged 12-07) | [PR #33682](https://github.com/ggml-org/llama.cpp/pull/33682) | Sparse MMA FlashAttention decode for `q8_0` KV via row converter (in-VRAM) | Upstreamed into `b13526` (already part of our baseline) | Complementary: `#33682` speeds up in-VRAM sparse FA; ours offloads cold KV out of VRAM |
| **`ggml-org/llama.cpp` Issue `#33776` & PR `#34075`** (`@technovelist`, `@nvmmonkey`, open) | 2026-12-05 / 12-08 | [Issue #33776](https://github.com/ggml-org/llama.cpp/issues/33776), [PR #34075](https://github.com/ggml-org/llama.cpp/pull/34075) | Sparse CUDA FA decode for `q4_0` KV cache | Native `q4_0` sparse decode path in VRAM | Complementary: our patch upgrades 256K keys from `q4_0` back to `q8_0` (with `q4_0` V) without overflowing 10 GB VRAM |
| **`ggml-org/llama.cpp` Discussion `#34013`** (`@Tsukabe-Admin`, branch `feat/qsa-ram-kv`) | 2026-12-07 (upd. 12-12) | [Discussion #34013](https://github.com/ggml-org/llama.cpp/discussions/34013), [`feat/qsa-ram-kv`](https://github.com/Tsukabe-Admin/llama.cpp/tree/feat/qsa-ram-kv) (`0d2bdfa1`, base `d521ac52`) | `LLAMA_QSA_RAM_KV=1`: 4 KiB-aligned host-RAM QSA KV + `cudaHostRegisterMapped` / Vulkan `VK_EXT_external_memory_host` + 8,192-row second-chance clock GPU-LRU (`GGML_OP_QSA_KV_CACHE`, 100% CUDA Graph reuse on `n_tokens == 1`) + `LLAMA_QSA_IDX_TYPE` | **Vulkan backend**, **multi-GPU (`FA_GPU=auto`)**, **asymmetric indexer quant (`LLAMA_QSA_IDX_TYPE=q4_0`, -47.1% indexer VRAM)**, `test-backend-ops` integration | **Multi-token single-shot GPU-LRU union** (`n_tokens * n_top_pool <= cap`, enabling zero-sync CUDA-graph **DFlash-2 speculative verify `n_tokens=3` + tail rollback**); **dedicated resident sink + local ring** (immune to cold thrash); **native GGML `CUDA_Host` buffer type** (Windows WDDM + Linux without `cudaHostRegister` WSL2/driver limits); **single-GPU 10 GB VRAM + `--moe-cache-mib` VRAM reinvestment** study; **collision-free per-ubatch staging** + batched GPU prefill |
| **`ggml-org/llama.cpp` PR `#34174` (merged) + `#35384` + `#35869`** (`@am17an`, open) | 2026-12-21 / 12-25 (upd. 12-28) | [PR #34174](https://github.com/ggml-org/llama.cpp/pull/34174), [PR #35384](https://github.com/ggml-org/llama.cpp/pull/35384), [PR #35869](https://github.com/ggml-org/llama.cpp/pull/35869) (`1900381c`) | `--kv-offload-dir` (file-backed, merged) -> `#35384` pinned mapped RAM -> `#35869` 32-way warp-managed GPU LRU row cache (4,096–8,192 rows/layer, ~43–86 MiB) during single-token decode | Ultra-compact diff (+269/-4 on top of `#35384`), warp-parallel 32-way set-associative LRU, file-backed fallback | `#35869` supports single-token decode only and matching K/V types (`F16` or `Q8_0`, no asymmetric `q8_0/q4_0` or multi-token DFlash-2 verify); ours handles asymmetric `q8_0/q4_0`, DFlash-2 multi-token verify, and GPU-side prefill batching |
| **`ggml-org/llama.cpp` PR `#34959`** (`@f0ld`, open) | 2026-12-17 | [PR #34959](https://github.com/ggml-org/llama.cpp/pull/34959) | Two prompt tokens per QSA K/V row list during prefill | Orthogonal QSA prefill row-list tuning | Orthogonal; could combine with batched prefill |

---

## 2. Deep Architectural Comparison: `Tsukabe-Admin/llama.cpp` (`#34013`, `0d2bdfa1`) vs Our `--flat-kv-pool-mib` (`b13526`)

Verified by inspecting the public branch `Tsukabe-Admin/llama.cpp` (`feat/qsa-ram-kv`, commit `0d2bdfa1`, merge base `d521ac52`, Dec 10 2026; 29 files changed vs base) across `docs/qsa-ram-kv.md`, `ggml/src/ggml-cuda/qsa-kv-cache.cu`, `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-kv-cache.cpp`, and `common/speculative.cpp`:

1. **Decode Multi-Token & Speculative Verification (`n_tokens > 1`):**
   - **`#34013`:** `qsa_kv_cache_plan_kernel` (`ggml/src/ggml-cuda/qsa-kv-cache.cu:5,68`) explicitly assumes `n_tokens == 1` (`k_idxs_raw[0]`). In `src/models/qwen4exp.cpp:1975`, any `n_tokens > 1` (including DFlash-2 3-token verification batches!) falls through to the CPU staging + push path (`qsa_ram_kv_plan_op` -> `qsa_ram_kv_stage_op` -> `qsa_ram_kv_prefill_push_op`), breaking zero-split GPU execution and CUDA Graph reuse on speculative steps.
   - **Ours (`--flat-kv-pool-mib`):** `flat_kv_pool_update_fast_kernel` deduplicates the union of cold blocks across any `n_tokens <= floor(cap / n_top_pool)` (`<= 6` tokens at 112 MiB) in a single shared-memory bitset pass, with zero host syncs and full CUDA Graph reuse during DFlash-2 3-token verification + tail `seq_rm` rollback.
2. **Cache Structure & Granularity:**
   - **`#34013`:** Row-granular (`8,192` individual rows/layer = ~65 MiB total for `q8_0/q4_0`), second-chance clock eviction in a single unified pool (sink + local + cold all compete for the same 8,192 slots).
   - **Ours:** Three-tier GPU layout per layer: dedicated **resident sink** (`64` rows) + **resident local ring** (`2,048` rows) + **block-granular (`group=4`) exact LRU cold pool** (`3,528` slots = `14,112` rows at 112 MiB, ~136 MiB total including staging/meta), plus **collision-free per-ubatch staging rows** (`stage_base`) so fragmented KV caches writing `c` and `c + local_ring_tokens` in one ubatch never race.
3. **Host Memory Registration & Platform Support:**
   - **`#34013`:** Allocates 4 KiB-aligned host memory (`_aligned_malloc` on Win32 / `posix_memalign` on POSIX) and registers it into CUDA via `cudaHostRegister(..., cudaHostRegisterMapped | cudaHostRegisterPortable)`. Its own docs (`docs/qsa-ram-kv.md`) report `cudaHostRegister` failures under WSL2 (confirmed independently by `@karankulshrestha` on Dec 10 on an 8 GB RTX 4060 laptop under WSL2, forcing fallback to CPU-LRU).
   - **Ours:** Allocates `mem_attn` directly through GGML's native `ggml_backend_dev_host_buffer_type(dev)` (`CUDA_Host` pinned mapped memory), verified natively on Windows 11 WDDM + RTX 3080 with `flat_kv_host_mapped()` guard and `sync_sink_from_archive()` on `state_read`.
4. **Hardware Target & MoE VRAM Reinvestment:**
   - **`#34013`:** Benchmarked on **2× RTX 2080 Ti (22 GiB total VRAM)** with `Qwen4-35B-A3B IQ3_XXS` (which fits in 22 GiB VRAM with 0 CPU MoE spills once KV is offloaded). Under `--fit`, Tsukabe-Admin explicitly rejected `--moe-cache-mib` (it evicted permanent GPU MoE layers) and draft speculation.
   - **Ours:** Targets a **single 10 GB VRAM GPU (RTX 3080)** running `Qwen4-35B-A3B Q4_K_M` (~20 GiB weights, which cannot fit in 10 GB VRAM). Here `--cpu-moe` + **`--moe-cache-mib`** + **DFlash-2** is the dominant performance regime: reinvesting the `1.1–1.9 GiB` freed KV VRAM directly into `--moe-cache-mib` (`768 -> 1,920 MiB` at 256K; `1,920 -> 2,560 MiB` at 128K) turns host-RAM KV into a **net decode speedup** at BOTH 128K and 256K while upgrading 256K keys from `q4_0` to `q8_0`.
5. **Prefill Architecture:**
   - **`#34013`:** Packs unique prefill rows on CPU and pushes them into a shared GPU-0 staging buffer (`u_max`, ~104 MiB at `MAX_U=131072`). Author reports `-40%` prefill at 64K (`1,008.5` vs `1,692.4 tok/s`), `+155%` at 512K (`986.3` vs `386.6 tok/s`, because stock spilled 23 MoE layers).
   - **Ours:** Stays 100% on GPU (`ggml_internal_flat_kv_prefill_attn`) with zero extra staging VRAM. Step 2's 1-group-at-a-time loop paid `-33%` to `-36%` cold prefill due to `128x` redundant full-pool FP16 conversions inside `BEST_FATTN_KERNEL_MMA_F16`; Step 5 batches `B` consecutive query groups (with safe binary-halving fallback to `B=1` on overflow) to eliminate that redundant conversion.
6. **Advantages of `#34013` Over Our Current Patch (Credited Plainly):**
   - Full **Vulkan** backend support (`VK_EXT_external_memory_host` + 3 GLSL compute shaders).
   - **Multi-GPU hybrid placement** (`LLAMA_QSA_RAM_KV_FA_GPU=auto`).
   - **Asymmetric GPU indexer quantization** (`LLAMA_QSA_IDX_TYPE=q4_0`), cutting GPU indexer VRAM by `-47.1%` (`680 -> 360 MiB` at 256K; `1,360 -> 720 MiB` at 512K) — a clear future optimization we can adopt orthogonally.

---

## 3. Direct Rival Race Decision (`#34013` on RTX 3080 10 GB)

**Decision:** Do **not** build or run `#34013` natively on the Windows host, and document plainly why `#34013` is cited with author-reported numbers rather than raced head-to-head in our native Windows DFlash-2 benchmark:
1. **Platform & WSL2 limitation:** `#34013`'s own documentation (`docs/qsa-ram-kv.md`) explicitly warns that `cudaHostRegister` fails and falls back to CPU-LRU under WSL2 (confirmed independently by `@karankulshrestha`'s Dec 10 RTX 4060 WSL2 test), and we did not compile or execute third-party forks directly on our Windows 11 test host.
2. **Non-equivalent speculative decode path:** `#34013`'s zero-split GPU-LRU only executes for `n_tokens == 1`, whereas our target 10 GB serving configuration uses DFlash-2 speculative verification (`n_tokens = 3`).
3. **Author-reported `#34013` numbers (clearly labeled in our README as author-reported on 2× RTX 2080 Ti 22 GiB, `Qwen4-35B-A3B IQ3_XXS`, no speculation):**
   - 64K CUDA: `1,008.5 PP / 68.29 TG` (vs stock `1,692.4 PP / 69.16 TG`, 0 spills)
   - 512K CUDA: `986.3 PP / 67.46 TG` @ 11K (`54.00 TG` @ 214K, 3/3 needles) vs stock CUDA `386.6 PP / 47.06 TG` (23 MoE spills)
   - 1M CUDA: `634.0 PP / 55.57 TG` vs stock Vulkan `58.7 PP / 16.30 TG`
4. **Author-reported `#35869` numbers (clearly labeled as author-reported on RTX PRO 6000 Blackwell, `Qwen4-35B-A3B Q4_K_M`, `Q8_0` K/V, 35.6K prompt, single-token decode):**
   - Pinned KV no cache: `134.07 tok/s` (`7.46 ms/tok`) -> 4,096 rows (`+43.13 MiB`): `165.08 tok/s` -> 8,192 rows (`+86.25 MiB`): `176.99 tok/s`.

---

## 4. Academic & Community Credits (Verified Primary Links)

- **HiSparse:** *HiSparse: Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management* ([arXiv:2608.07009](https://arxiv.org/abs/2608.07009)) — hierarchical host-offloaded KV with fixed GPU LRU cache and fused CUDA-graph kernels in SGLang.
- **FlatCake:** Huang et al., *A Flat KV Cache Storage Architecture for LLM Serving* ([arXiv:2610.38355](https://arxiv.org/abs/2610.38355)) — flat peer-media DRAM/NVMe KV storage architecture with GPUDirect Storage.
- **SamKV:** Cao et al., *Sparse Attention across Multiple-context KV Cache* ([arXiv:2508.11661](https://arxiv.org/abs/2508.11661)) — multi-context KV cache sparsification.
- **SparseEngine:** [CURRENTF/SparseEngine](https://github.com/CURRENTF/SparseEngine) — sparse-first LLM inference engine with native sparse KV lifecycle contracts.
- **Community "Flat Inference" Equation Sheets (Dec 2026):**
  - `@whyarethis` ([X post 2136571946267799797](https://x.com/whyarethis/status/2136571946267799797)) — initial "Flat inference" framing (constant VRAM & decode latency across context length).
  - `@SFourdrinier` ([X post 2136633282938953934](https://x.com/sfourdrinier/status/2136633282938953934)) — KL-bounded sub-block fixes and GQA shared/per-head analysis.
  - `@ChezRD` ([X post 2136603979542864371](https://x.com/ChezRD/status/2136603979542864371)) — block packing and sticky VRAM LRU dual-ascent cache rules.
