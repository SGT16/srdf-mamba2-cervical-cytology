#!/usr/bin/env bash
set -euo pipefail

if ! grep -qi microsoft /proc/sys/kernel/osrelease; then
  echo "This validated setup targets WSL2." >&2
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV="$PROJECT_ROOT/.cervicalenv"
cd "$PROJECT_ROOT"

"$PYTHON_BIN" - <<'PY'
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        "The validated binary-wheel setup requires Python 3.12; "
        f"found {sys.version.split()[0]}."
    )
PY

if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip setuptools wheel packaging ninja

if ! "$VENV/bin/python" - <<'PY' >/dev/null 2>&1
import torch
raise SystemExit(not (
    torch.__version__.startswith("2.9.1")
    and torch.version.cuda == "12.8"
    and torch.cuda.is_available()
))
PY
then
  "$VENV/bin/python" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
fi

"$VENV/bin/python" -m pip install -r requirements.txt
"$VENV/bin/python" -m pip install --no-deps mambavision==1.2.0

MAMBAVISION_SOURCE="$VENV/lib/python3.12/site-packages/mambavision/models/mamba_vision.py"
if [[ -f "$MAMBAVISION_SOURCE" ]]; then
  "$VENV/bin/python" - "$MAMBAVISION_SOURCE" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
replacements = {
    "from timm.models.registry import register_model":
        "from timm.models import register_model",
    "from timm.models.layers import":
        "from timm.layers import",
}
for old, new in replacements.items():
    if new in text:
        continue
    if old not in text:
        raise SystemExit(f"Unexpected MambaVision source; missing {old!r} in {path}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8", newline="\n")
PY
fi

if ! "$VENV/bin/python" -c 'from mamba_ssm import Mamba2' >/dev/null 2>&1; then
  CAUSAL_CONV_WHEEL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  MAMBA_WHEEL="https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
  "$VENV/bin/python" -m pip install --no-deps "$CAUSAL_CONV_WHEEL" "$MAMBA_WHEEL"
fi

third_party_args=(--vmamba)
if [[ "${SRDF_WITH_MEDMAMBA:-0}" == "1" ]]; then
  third_party_args=(--with-medmamba)
fi
bash "$PROJECT_ROOT/setup_third_party.sh" "${third_party_args[@]}"

"$VENV/bin/python" -m pip install --no-deps --editable .
"$VENV/bin/python" - <<'PY'
import torch
from mamba_ssm import Mamba2

assert torch.cuda.is_available(), "CUDA GPU is not visible inside WSL2."
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"gpu={torch.cuda.get_device_name(0)}")
print(f"bf16={torch.cuda.is_bf16_supported()}")
print(f"Mamba2={Mamba2.__name__}")
PY

echo "Environment ready: $VENV"
if [[ "${SRDF_WITH_MEDMAMBA:-0}" != "1" ]]; then
  echo "MedMamba was not fetched. See THIRD_PARTY_NOTICES.md before opting in."
fi
