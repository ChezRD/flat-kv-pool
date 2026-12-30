#!/usr/bin/env bash
# One-command Linux builder for llama.cpp + Flat KV Pool (--flat-kv-pool).
# Usage:
#   ./scripts/build-linux.sh                  # Auto-detects CUDA GPU (or CPU-only if no nvcc)
#   ./scripts/build-linux.sh --arch 86        # Target specific CUDA compute capability (e.g. 75, 86, 89, 90)
#   ./scripts/build-linux.sh --arch "75;80;86;89;90"  # Portable multi-GPU binary
#   ./scripts/build-linux.sh --cpu-only       # CPU-only build (reference / no CUDA toolkit)
#   ./scripts/build-linux.sh --dir /path/new  # Build in a new or empty directory
set -euo pipefail

PINNED_COMMIT="d2413cefa0463c8ca4750225398f711067d46bd1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_FILE="${REPO_ROOT}/patches/flat-kv-pool-b13526.patch"
WORK_DIR="${PWD}/llama.cpp-flat-kv"
CUDA_ARCH="native"
CPU_ONLY=0
JOBS="$(nproc 2>/dev/null || echo 4)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) CUDA_ARCH="$2"; shift 2 ;;
    --dir) WORK_DIR="$2"; shift 2 ;;
    --jobs|-j) JOBS="$2"; shift 2 ;;
    --cpu-only) CPU_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: patch not found at ${PATCH_FILE}" >&2
  exit 1
fi

# Safety guard: refuse to reset, clean, or overwrite any existing non-empty directory.
if [[ -e "${WORK_DIR}" ]]; then
  if [[ ! -d "${WORK_DIR}" ]] || [[ -n "$(ls -A "${WORK_DIR}" 2>/dev/null)" ]]; then
    echo "ERROR: work directory already exists and is not empty: ${WORK_DIR}" >&2
    echo "Refusing to modify, reset, or clean an existing directory." >&2
    echo "Pass --dir <new-empty-directory> or remove the existing directory yourself first." >&2
    exit 1
  fi
fi

echo "==> [1/4] Cloning pinned llama.cpp (${PINNED_COMMIT:0:10}) into ${WORK_DIR}"
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "${WORK_DIR}"
git -C "${WORK_DIR}" fetch --depth 1 origin "${PINNED_COMMIT}" >/dev/null 2>&1 || true
git -C "${WORK_DIR}" checkout "${PINNED_COMMIT}"

echo "==> [2/4] Applying Flat KV Pool patch"
git -C "${WORK_DIR}" apply --check "${PATCH_FILE}"
git -C "${WORK_DIR}" apply "${PATCH_FILE}"

CMAKE_ARGS=(
  -S "${WORK_DIR}"
  -B "${WORK_DIR}/build"
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_BUILD_SERVER=ON
  -DLLAMA_BUILD_TESTS=ON
  -DLLAMA_BUILD_EXAMPLES=OFF
)

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi

TARGETS=(llama-server llama-cli test-flat-kv-pool)
if [[ "${CPU_ONLY}" -eq 0 ]] && command -v nvcc >/dev/null 2>&1; then
  echo "==> [3/4] Configuring CUDA build (arch=${CUDA_ARCH}, jobs=${JOBS})"
  CMAKE_ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
  TARGETS+=(test-flat-kv-pool-cuda)
else
  echo "==> [3/4] Configuring CPU-only build (no nvcc or --cpu-only set, jobs=${JOBS})"
  CMAKE_ARGS+=(-DGGML_CUDA=OFF)
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${WORK_DIR}/build" --target "${TARGETS[@]}" -j "${JOBS}"

echo "==> [4/4] Running Flat KV Pool unit tests"
"${WORK_DIR}/build/bin/test-flat-kv-pool"
if [[ -x "${WORK_DIR}/build/bin/test-flat-kv-pool-cuda" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  "${WORK_DIR}/build/bin/test-flat-kv-pool-cuda"
fi

echo ""
echo "BUILD COMPLETE! Binaries are in: ${WORK_DIR}/build/bin"
echo "Quick Start:"
echo "  ${WORK_DIR}/build/bin/llama-server -m <model.gguf> -c 131072 -fa on -ctk q8_0 -ctv q4_0 --flat-kv-pool"
