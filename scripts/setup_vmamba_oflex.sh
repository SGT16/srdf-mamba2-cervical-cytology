#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON="$PROJECT_ROOT/.cervicalenv/bin/python"
CUDA_PREFIX="$PROJECT_ROOT/.cuda-12.8"
ARCHIVE_DIR="$PROJECT_ROOT/.cache/cuda-redist"
NVCC_ARCHIVE="$ARCHIVE_DIR/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz"
NVCC_URL="https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz"
NVCC_SHA256="9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing WSL virtual environment: $PYTHON" >&2
  exit 1
fi

if [[ ! -d "$PROJECT_ROOT/third_party/VMamba/kernels/selective_scan" ]]; then
  echo "VMamba is missing. Run: bash setup_third_party.sh --vmamba" >&2
  exit 1
fi

"$PYTHON" -m pip install \
  "cuda-toolkit==12.8.0" \
  "nvidia-cuda-nvcc-cu12==12.8.93" \
  "nvidia-cuda-cccl-cu12==12.8.90"

mkdir -p "$ARCHIVE_DIR" "$CUDA_PREFIX"
if [[ ! -f "$NVCC_ARCHIVE" ]]; then
  curl -L --fail --retry 3 -o "$NVCC_ARCHIVE" "$NVCC_URL"
fi
printf '%s  %s\n' "$NVCC_SHA256" "$NVCC_ARCHIVE" | sha256sum -c -

if [[ ! -x "$CUDA_PREFIX/bin/nvcc" ]]; then
  tar -xJf "$NVCC_ARCHIVE" --strip-components=1 -C "$CUDA_PREFIX"
fi

SITE_PACKAGES="$PROJECT_ROOT/.cervicalenv/lib/python3.12/site-packages"
RUNTIME_ROOT="$SITE_PACKAGES/nvidia/cuda_runtime"
CCCL_ROOT="$SITE_PACKAGES/nvidia/cuda_cccl"
mkdir -p "$CUDA_PREFIX/include" "$CUDA_PREFIX/lib64"
cp -a "$RUNTIME_ROOT/include/." "$CUDA_PREFIX/include/"
cp -a "$RUNTIME_ROOT/lib/." "$CUDA_PREFIX/lib64/"
cp -a "$CCCL_ROOT/include/." "$CUDA_PREFIX/include/"

export CUDA_HOME="$CUDA_PREFIX"
export PATH="$CUDA_HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export MAX_JOBS="${MAX_JOBS:-4}"

"$CUDA_HOME/bin/nvcc" --version
cd "$PROJECT_ROOT/third_party/VMamba/kernels/selective_scan"
"$PYTHON" -m pip install . --no-build-isolation --force-reinstall --no-deps

cd "$PROJECT_ROOT"
"$PYTHON" - <<'PY'
import selective_scan_cuda_oflex
import torch

print(f"OFlex: {selective_scan_cuda_oflex.__file__}")
print(f"torch={torch.__version__}; torch CUDA={torch.version.cuda}")
PY
