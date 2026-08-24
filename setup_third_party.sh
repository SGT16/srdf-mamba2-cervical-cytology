#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD_PARTY_ROOT="$PROJECT_ROOT/third_party"

VMAMBA_URL="https://github.com/MzeroMiko/VMamba.git"
VMAMBA_COMMIT="2ed52ead062a51a64521ed3871d52914bf532876"
MEDMAMBA_URL="https://github.com/YubiaoYue/MedMamba.git"
MEDMAMBA_COMMIT="104beb3d641d67cef6f09b94ac299083d91bc417"

fetch_vmamba=1
fetch_medmamba=0

usage() {
  cat <<'EOF'
Usage: bash setup_third_party.sh [--vmamba] [--with-medmamba|--all]

VMamba is fetched by default. MedMamba is optional because no repository
license was present at the pinned upstream commit. Review its upstream terms
before choosing --with-medmamba.
EOF
}

for argument in "$@"; do
  case "$argument" in
    --vmamba) fetch_vmamba=1 ;;
    --with-medmamba|--all) fetch_vmamba=1; fetch_medmamba=1 ;;
    --medmamba-only) fetch_vmamba=0; fetch_medmamba=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $argument" >&2; usage >&2; exit 2 ;;
  esac
done

command -v git >/dev/null 2>&1 || {
  echo "git is required to fetch the optional model implementations." >&2
  exit 1
}
mkdir -p "$THIRD_PARTY_ROOT"

clone_at_commit() {
  local url="$1"
  local commit="$2"
  local destination="$3"

  if [[ -e "$destination" && ! -d "$destination/.git" ]]; then
    echo "Refusing to replace non-git path: $destination" >&2
    exit 1
  fi
  if [[ ! -d "$destination/.git" ]]; then
    git clone --filter=blob:none "$url" "$destination"
    git -C "$destination" checkout --detach "$commit"
    return
  fi

  local current
  current="$(git -C "$destination" rev-parse HEAD)"
  if [[ "$current" != "$commit" ]]; then
    if ! git -C "$destination" diff --quiet ||
       ! git -C "$destination" diff --cached --quiet; then
      echo "Refusing to change a modified checkout: $destination" >&2
      exit 1
    fi
    git -C "$destination" fetch --filter=blob:none origin "$commit"
    git -C "$destination" checkout --detach "$commit"
  fi
}

apply_compatibility_patches() {
  python3 - "$PROJECT_ROOT" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])


def replace_exact(relative_path: str, old: str, new: str) -> None:
    path = root / relative_path
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    count = text.count(old)
    if count != 1:
        raise SystemExit(
            f"Compatibility patch expected one match in {path}, found {count}."
        )
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


vmamba = root / "third_party" / "VMamba"
if vmamba.exists():
    replace_exact(
        "third_party/VMamba/classification/models/csms6s.py",
        "@torch.cuda.amp.custom_fwd",
        '@torch.amp.custom_fwd(device_type="cuda")',
    )
    replace_exact(
        "third_party/VMamba/classification/models/csms6s.py",
        "@torch.cuda.amp.custom_bwd",
        '@torch.amp.custom_bwd(device_type="cuda")',
    )
    amp_compatibility = (
        "from functools import partial\n\n"
        "from torch.amp import custom_bwd as _custom_bwd, custom_fwd as _custom_fwd\n\n"
        'custom_fwd = partial(_custom_fwd, device_type="cuda")\n'
        'custom_bwd = partial(_custom_bwd, device_type="cuda")'
    )
    replace_exact(
        "third_party/VMamba/classification/models/mamba2/layer_norm.py",
        "from torch.cuda.amp import custom_fwd, custom_bwd",
        amp_compatibility,
    )
    replace_exact(
        "third_party/VMamba/classification/models/mamba2/ssd_combined.py",
        "from torch.cuda.amp import custom_bwd, custom_fwd",
        amp_compatibility,
    )
    for relative_path in (
        "third_party/VMamba/classification/models/vmamba.py",
        "third_party/VMamba/vmamba.py",
    ):
        replace_exact(
            relative_path,
            "from timm.models.layers import DropPath, trunc_normal_",
            "from timm.layers import DropPath, trunc_normal_",
        )

medmamba = root / "third_party" / "MedMamba"
if medmamba.exists():
    replace_exact(
        "third_party/MedMamba/MedMamba.py",
        "from timm.models.layers import DropPath, to_2tuple, trunc_normal_",
        "from timm.layers import DropPath, to_2tuple, trunc_normal_",
    )
PY
}

if [[ "$fetch_vmamba" -eq 1 ]]; then
  clone_at_commit "$VMAMBA_URL" "$VMAMBA_COMMIT" "$THIRD_PARTY_ROOT/VMamba"
fi

if [[ "$fetch_medmamba" -eq 1 ]]; then
  cat >&2 <<'EOF'
NOTICE: MedMamba did not contain a repository license at the pinned commit.
This script does not redistribute its source. By continuing, you are fetching
it directly from the upstream repository and remain responsible for checking
the terms applicable to your use.
EOF
  clone_at_commit "$MEDMAMBA_URL" "$MEDMAMBA_COMMIT" "$THIRD_PARTY_ROOT/MedMamba"
fi

apply_compatibility_patches

if [[ "$fetch_vmamba" -eq 1 ]]; then
  echo "VMamba: $(git -C "$THIRD_PARTY_ROOT/VMamba" rev-parse HEAD)"
fi
if [[ "$fetch_medmamba" -eq 1 ]]; then
  echo "MedMamba: $(git -C "$THIRD_PARTY_ROOT/MedMamba" rev-parse HEAD)"
fi
