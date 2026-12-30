# Pre-Registered Benchmark Plan — Flat KV Pool (`--flat-kv-pool-mib`) on `llama.cpp b13526`

- **Plan Version:** `v1.0-preregistered`
- **Date Registered (UTC):** `2026-12-29T21:52:00Z` (written and SHA-256 hashed BEFORE the first scored run)
- **Target Hardware:** Single NVIDIA GeForce RTX 3080 (`10,240 MiB` VRAM, SM 8.6), AMD Ryzen 9 3900XT, 128 GiB DDR4-2400, Windows 11 (WDDM).
- **Target Model:** `Qwen4-35B-A3B-Q4_K_M` (3-shard GGUF) + DFlash-2 speculative draft model (`dflash2-Qwen4-35B-A3B-Q4_K_M-attn_input.gguf` at 128K; `dflash2-Qwen4-35B-A3B-Q4_K_M.gguf` at 256K).
- **Engine Binaries:**
  - Candidate & Same-Binary Baseline: `llama.cpp b13526` (`d2413ce`) + Flat KV Pool patch (Step 2 + Step 5 adaptive multi-group prefill batching, strictly off-by-default at `--flat-kv-pool-mib 0`).
  - Live 256K Control Binary: Stock `llama.cpp b13267` (`q4_0/q4_0`, `--moe-cache-mib 768`).
- **Scope Qualifier (Rule 8):** All measured numbers in this plan cover **1 GPU (RTX 3080 10 GB)** and **1 model (`Qwen4-35B-A3B Q4_K_M`)**. Results do not claim generalization to other GPUs, models, or multi-GPU rigs without separate measurement.

---

## 1. Research Questions

1. **VRAM Scaling:** Does moving QSA cold KV storage to pinned host RAM (`CUDA_Host`) with a fixed `112 MiB` GPU cold LRU pool (`--flat-kv-pool-mib 112`) cap 128K->256K GPU KV+indexer+pool VRAM growth to `<= 25%` of standard `q8_0/q4_0` KV growth (`+1,380 MiB`), while keeping `>= 1,024 MiB` VRAM free on a 10 GB card?
2. **Decode & Multi-Turn Throughput (Same-Binary Ablation + 256K Comparison):**
   - Isolating the pool alone (`flat-128k-same-moe` vs `stock-128k`, both `--moe-cache-mib 1920`): what is the exact decode/prefill cost and VRAM savings of the flat pool?
   - Reinvesting freed VRAM into `--moe-cache-mib` (`flat-128k-reinvest`, `moe=2560` vs `stock-128k`, `moe=1920`): does VRAM reinvestment yield a net decode speedup at 128K?
   - At 256K (`flat-256k-q8q4`, `moe=1920`, `q8/q4` vs `live-256k-q4`, `moe=768`, `q4/q4`): does Flat KV Pool beat the live 256K route in decode speed while upgrading KV keys from `q4_0` to `q8_0`?
3. **Cold Prefill Recovery (Step 5):** Does adaptive multi-group prefill batching (`max_batch=32` with safe overflow-halving fallback) recover the `-33%` to `-36%` cold-prefill regression measured in Step 3 (`445–459 tok/s`) toward stock prefill speed (`~680–700 tok/s`)?
4. **Quality & Output Parity:** On `50` fresh public licensed prompts (never used for tuning) exercising cold-pool reads over an 8K-token context, plus 3-needle retrieval verified inside final `message.content` at 105K and 190K tokens, plus 5 executable coding tasks (`duration`, `intervals`, `lru`, `csv`, `bug`), does Flat KV Pool preserve output quality and exact parity (`flat-128k` vs `stock-128k`) and improve 256K coding reliability (`flat-256k q8/q4` vs `live-256k q4/q4`)?

---

## 2. Experimental Arms

All arms run with `-fit off -ngl 99 -fa on -t 4 -tb 8 --cpu-moe -lm none --moe-cache-cpu-share 0 -ub 512 --spec-type draft-dflash2 --spec-draft-ngl 99 --spec-draft-n-ubatch 32 --spec-draft-n-max 2 -np 1`, `temperature=0`, `seed=42`, `enable_thinking=false` (except 5-task coding parity which uses the standard template setting).

| Arm ID | Binary | Context | KV (`K/V`) | `--moe-cache-mib` | `--flat-kv-pool-mib` | Role |
|---|---|---:|---|---:|---:|---|
| `stock-128k` | `b13526` (same bin) | `131,072` | `q8_0 / q4_0` | `1,920` | `0` (OFF) | Fair untouched 128K baseline |
| `flat-128k-same-moe` | `b13526` (same bin) | `131,072` | `q8_0 / q4_0` | `1,920` | `112` | Ablation: isolates pure pool speed & VRAM delta |
| `flat-128k-reinvest` | `b13526` (same bin) | `131,072` | `q8_0 / q4_0` | `2,560` | `112` | 128K candidate with freed VRAM reinvested |
| `live-256k-q4` | `b13267` (live 256K) | `262,144` | `q4_0 / q4_0` | `768` | `0` (N/A) | Live 256K baseline |
| `flat-256k-q8q4` | `b13526` (same bin) | `262,144` | `q8_0 / q4_0` | `1,920` | `112` | 256K candidate (higher K precision + 2.5x MoE cache) |

*Prior-Art Rival Note (`ggml-org/llama.cpp` Discussion `#34013` / `feat/qsa-ram-kv` & PR `#35869`):* Audited in `PRIOR-ART.md`. Neither `#34013` nor `#35869` supports multi-token zero-split GPU-LRU for DFlash-2 verification (`n_tokens > 1`), and third-party forks are not run natively on the Windows host (nor is `#34013` supported under WSL2 `cudaHostRegister`). Their author-reported numbers are cited with full qualifiers in the README.

---

## 3. Datasets & Prompts (Zero Overlap With Tuning)

Tuning and trace-replay design used **only** Project Gutenberg #2600 (*War and Peace*) and `llama.cpp` C++ source files. All scored prompts below are strictly fresh public licensed sources:

1. **Part A — Long-Context Interleaved Speed, VRAM & Content-Needle Suite (`5` fresh-start repeats per arm, interleaved rounds `R1..R5`):**
   - **128K document (~105K tokens):** Project Gutenberg #2701 (*Moby-Dick*, Public Domain, `sha256: b5e88b71a1cda068...`) with 3 unique embedded needle codes at 12%, 50%, 88% positions (`cache_prompt=false` on Turn 1; `cache_prompt=true` multi-turn follow-up on Turn 2).
   - **256K document (~190K tokens):** Project Gutenberg #2701 + #1342 (*Moby-Dick* + *Pride and Prejudice*, Public Domain, `sha256: db9ada266958b187...`) with 3 unique embedded needle codes at 12%, 50%, 88% (`cache_prompt=false` on Turn 1; `cache_prompt=true` follow-up on Turn 2).
   - Needles are scored strictly inside final **`message.content`** (not `reasoning_content`).
2. **Part B — 50 Fresh Public Licensed Multi-Domain Prompts (`prompts_50.json`, `sha256: 613f7a257b8cf48dedccd0aa0831e3e10b12c206eac1b1c6951304ce1472519f`):**
   - **20 Math (`gsm8k_00..19`):** `openai/grade-school-math` test split (MIT License), exact numerical grading.
   - **15 Code (`humaneval_00..14`):** `openai/human-eval` (MIT License), executable Python unit-test grading.
   - **15 Science MC (`arc_00..14`):** `allenai/ai2_arc` ARC-Challenge test split (CC-BY-SA-4.0), exact choice label grading.
   - **Cold-Pool Activation:** Every prompt runs under a shared ~8,192-token public-domain reading prefix from Project Gutenberg #84 (*Frankenstein*, Public Domain, `sha256: 2b97b7f8aad50864...`), exceeding the 2,112-token resident sink+ring by ~4x so cold-pool reads from `CUDA_Host` RAM are exercised on every prompt. Exact output string parity is logged for all 50 prompts (`stock-128k` vs `flat-128k-reinvest`; `live-256k-q4` vs `flat-256k-q8q4`).
3. **Part C — 5-Task Executable Coding Parity (`duration`, `intervals`, `lru`, `csv`, `bug`):**
   - Executed with zero prefix on `stock-128k`, `flat-128k-reinvest`, `live-256k-q4`, and `flat-256k-q8q4` to test whether `flat-256k-q8q4` fixes `live-256k-q4`'s historical `4/5` (`duration`) miss.

---

## 4. Statistics, Pass Lines & Exclusion Rules

- **Headline Metrics:** Median, IQR (`P75 - P25`), min/max, and 95% bootstrap CI (`10,000` resamples) across the `5` interleaved fresh-start repeats for:
  - Cold Prefill (`tok/s`), Turn-1 Decode (`tok/s`), Turn-2 Cached Follow-up Wall (`s`) and Decode (`tok/s`), Peak GPU VRAM (`MiB`), Min Free GPU VRAM (`MiB`), Needle Recall in `message.content`, and Exact Output Match Rate.
- **Pre-Registered Pass Lines:**
  1. **VRAM Floor:** `min_free_mib >= 1,024 MiB` on 100% of telemetry samples across all runs.
  2. **VRAM Scaling:** Exact `-lv 4` trunk KV+IDX+Pool VRAM growth 128K->256K `<= 25.0%` of standard `q8_0/q4_0` `+1,380 MiB` growth (already verified `24.73%` on Step 5 binary).
  3. **256K Decode Win:** `flat-256k-q8q4` median decode `tok/s` > `live-256k-q4` median decode `tok/s` with non-overlapping 95% CI.
  4. **128K Reinvest Non-Regression / Win:** `flat-128k-reinvest` median decode `tok/s` >= `0.97 * stock-128k` median decode `tok/s`.
  5. **Step 5 Cold Prefill Recovery:** Report exact cold prefill `tok/s` and `%` delta vs baseline honestly (target `>= 550 tok/s`, i.e., recovering most of Step 3's `-33%` to `-36%` penalty; publish exact measured result even if lower).
  6. **Quality Preservation:** `100%` (`15/15`) needle recall in final `message.content` across all 5 repeats per arm; `flat-128k-reinvest` accuracy within `<= 2` prompts (`4 pp`) of `stock-128k` on the 50-prompt public suite (with every single output diff logged and explained).
- **Exclusion / Abort Rules (Logged, Never Silently Dropped):**
  - Any repeat aborted due to foreign GPU compute app, `min_free_mib < 1,024 MiB`, failed `nvidia-smi` telemetry, `cache_n != 0` on Turn 1, or thermal throttle (`temp >= 85 C`) is **recorded in raw evidence as `excluded: true` with exact reason** and never silently deleted.
  - All negative results and regressions remain visible in the published README and raw JSONs.

---

## 5. Change Log

- `2026-12-29T21:52:00Z` (`v1.0-preregistered`): Initial plan written prior to any scored benchmark execution.
