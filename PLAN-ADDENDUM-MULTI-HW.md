# Pre-Registered Addendum — Multi-Hardware Expansion (`sm_75` Turing 6 GB + `sm_89` Ada 24 GB 512K)

- **Addendum Version:** `v1.1-multi-hardware-addendum`
- **Date Registered (UTC):** `2026-12-29T22:08:00Z` (written and SHA-256 hashed BEFORE any `sm_75` GPU or `sm_89` L4 scored run; original `PLAN.md` `v1.0-preregistered` remains byte-for-byte immutable at sha256 `218052fbdb8c81117e5671b0b45f292c7de11105e72c03d52b21e992858dc602`)
- **Reason for Addendum:** Expand validation from a single Windows 10 GB Ampere GPU to hardware-agnostic multi-architecture coverage (Linux + Windows, `sm_75` Turing 6 GB, `sm_86` Ampere 10 GB, `sm_89` Ada 24 GB, and `ggml-cpu` reference) and verify `--flat-kv-pool-mib auto`, upper-cap clamping, pinned-memory allocation guard, and `flat_kv_pool_update_general_kernel` (`>65,536` groups / 512K context).

---

## Additional Verification Arms

### 1. Linux `sm_75` Turing 6 GB (RTX 2060 6 GB, Ubuntu/Arch Linux, CUDA `sm_75`)
- **Build check:** Clean upstream `llama.cpp` (`d2413ce`) + `flat-kv-pool-b13526.patch` compiled via standard CMake (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`) with zero hardcoded paths or architecture assumptions.
- **Bit-exact unit tests:**
  - CPU reference (`test-flat-kv-pool`): all tests `0.000e+00`.
  - Real `sm_75` CUDA (`test-flat-kv-pool-cuda`): Tests `3a-3j` including **`CUDA 3j` (`KV_SIZE=262,148`, `max_groups=65,537`, forcing `flat_kv_pool_update_general_kernel`)**, all `0.000e+00`, plus negative fault injection (`3f-neg` must diverge).
- **Live 6 GB Inference (`Qwen4-35B-A3B Q4_K_M`, `q8_0/q4_0`):**
  - `hb-stock-64k`: `-c 65536 --flat-kv-pool-mib 0 --moe-cache-mib 0`
  - `hb-flat-auto-64k-same-moe`: `-c 65536 --flat-kv-pool-mib auto` (auto-sizes to `64 MiB` on `<= 8 GiB` VRAM) `--moe-cache-mib 0`
  - `hb-flat-auto-64k-reinvest`: `-c 65536 --flat-kv-pool-mib auto` (`64 MiB`) `--moe-cache-mib 512`
  - `hb-flat-auto-128k`: `-c 131072 --flat-kv-pool-mib auto` (`64 MiB`) `--moe-cache-mib 256` (proves 128K `q8_0/q4_0` fits on a 6 GB Turing laptop GPU with `3/3` content needles!)

### 2. Linux `sm_89` Ada 24 GB (NVIDIA L4 24 GB, Linux, CUDA `sm_89`)
- **Build check:** Clean upstream `llama.cpp` (`d2413ce`) + `flat-kv-pool-b13526.patch` compiled via standard CMake (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`).
- **Bit-exact unit tests:** CPU `test-flat-kv-pool` + real `sm_89` CUDA `test-flat-kv-pool-cuda` (`3a-3j` incl. `general_kernel`, `0.000e+00`).
- **Live 24 GB Inference (`Qwen4-35B-A3B Q4_K_M`, `q8_0/q4_0`, 256K & 512K):**
  - `l4-stock-256k`: `-c 262144 --flat-kv-pool-mib 0 --moe-cache-mib 12288`
  - `l4-flat-auto-256k-same-moe`: `-c 262144 --flat-kv-pool-mib auto` (`112 MiB`) `--moe-cache-mib 12288`
  - `l4-flat-auto-256k-reinvest`: `-c 262144 --flat-kv-pool-mib auto` (`112 MiB`) `--moe-cache-mib 14336`
  - `l4-stock-512k`: `-c 524288 --flat-kv-pool-mib 0 --moe-cache-mib 9216` (~270K fresh prompt tokens)
  - `l4-flat-auto-512k-reinvest`: `-c 524288 --flat-kv-pool-mib auto` (`224 MiB`, live `general_kernel` execution at `>65,536` groups) `--moe-cache-mib 13312` (~270K fresh prompt tokens, `3/3` content needles)

---

## Pass Lines & Reporting Rules
- Every multi-hardware build and unit test must pass with `max_abs_diff = 0.000e+00` and fault-injection divergence.
- Every measured arm records exact GPU name, driver, CUDA version, `-lv 4` buffer lines, `min_free_mib`, `max_used_mib`, prompt tokens, cold prefill `tok/s`, decode `tok/s`, and `3/3` needles in final `message.content`.
- Backends not tested on real hardware (Vulkan, Metal, ROCm) are explicitly listed as **not implemented / not tested** in the README backend matrix; never ship or claim an untested backend.
