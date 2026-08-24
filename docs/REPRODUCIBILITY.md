# Reproducibility guide

This repository provides fixed protocol and run-profile files. Reproduction
requires user-provided datasets, compatible NVIDIA hardware, and the external
software described in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
Generated metrics and artifacts remain local and are not published in this
repository.

## Validated software stack

The study environment used WSL2 with an NVIDIA RTX A5500 and the following core
versions:

| Component | Version |
|---|---|
| Python | 3.12.11 |
| PyTorch | 2.9.1+cu128 |
| torchvision | 0.24.1 |
| CUDA | 12.8 |
| cuDNN | 9.10.2 |
| timm | 1.0.27 |
| mamba-ssm | 2.3.2.post1 |
| scikit-learn | 1.9.0 |
| pandas | 2.3.3 |

Direct Python dependencies are pinned in `requirements.txt`. PyTorch and
torchvision are installed separately so that pip cannot silently select a
CPU-only build.

## Create the environment

From WSL2:

```bash
bash scripts/setup_wsl.sh
bash scripts/setup_vmamba_oflex.sh
source .cervicalenv/bin/activate
```

The default setup retrieves the pinned MIT-licensed VMamba revision. The OFlex
setup command builds its selective-scan CUDA extension using a project-local
CUDA toolchain. MedMamba requires an explicit opt-in because no license file
was verified at its pinned commit:

```bash
SRDF_WITH_MEDMAMBA=1 bash scripts/setup_wsl.sh
```

The full core profile references MedMamba. Review all external terms before
opting in. MambaVision 1.2.0 is governed by the NVIDIA Source Code License-NC.

Verify the main runtime:

```bash
python - <<'PY'
import torch
import torchvision
import timm
from mamba_ssm import Mamba2

print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("timm", timm.__version__)
print("cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
print("bf16", torch.cuda.is_bf16_supported())
print("Mamba2", Mamba2.__name__)
PY
```

## Configure and check local data

Set one environment variable; do not edit YAML files to insert a machine-specific
path:

```bash
export CERVICAL_DATA_ROOT=/absolute/path/to/cervical-data
```

Follow [DATASETS.md](DATASETS.md), then validate every configured protocol:

```bash
for config in configs/protocols/*.yaml; do
  cervical-check --config "$config"
done

python scripts/audit_dataset_grouping.py
```

The protocol files use group-aware folds. Source-image or mini-patch identifiers
are kept disjoint across training, validation, and test where those identifiers
are available. The split seed is fixed independently of the training seeds, so
every model uses the same data assignment.

## Fixed training behavior

The YAML files under `configs/protocols/` are authoritative. They define image
size, grouping, class mapping, training hyperparameters, early stopping,
precision, and artifact behavior. The profiles in `configs/profiles.yaml` select
the final model panels, protocols, training seeds, and folds.

All configured models are trained without pretrained weights. Online stochastic
augmentation is applied only to training inputs; validation and test transforms
are deterministic. Checkpoints are selected by validation macro-F1 without
using the test partition.

Avoid changing command-line parameters during a final rerun. Reduced epochs,
selected folds, or selected models are appropriate for smoke tests only and
should use a separate output namespace.

## Inspect and run profiles

Preview commands first:

```bash
python scripts/run_profile.py --profile standalone_core --dry-run
python scripts/run_profile.py --profile standalone_progressive --dry-run
python scripts/run_profile.py --profile standalone_ablation --dry-run
```

Run the profiles:

```bash
python scripts/run_profile.py --profile standalone_core
python scripts/run_profile.py --profile standalone_progressive
python scripts/run_profile.py --profile standalone_ablation
```

The runner records resolved configuration, split and training seeds, software
and hardware metadata, training history, predictions, timing, and complexity
trace status in the local `outputs/` tree.

## Local post-processing

After the requested profiles have completed:

```bash
python scripts/postprocess_standalone.py

python scripts/audit_protocol_fairness.py \
  --results-root outputs/v2/standalone \
  --configs-root configs/protocols \
  --destination outputs/v2/protocol_fairness_audit
```

Post-processing averages training-seed probabilities within each held-out fold
and assembles out-of-fold predictions locally. Source groups, rather than
individual derivative crops, are used for the configured bootstrap procedure.

All `outputs/` content is ignored by Git. Before sharing any local export,
replace absolute file paths with relative sample identifiers and inspect
workbooks, CSV files, and metadata for usernames, mount points, dataset
locations, or unintended image information.

## Determinism boundary

Python, NumPy, PyTorch, and CUDA seeds are set and logged. Deterministic
algorithms are not forced because several Mamba CUDA kernels do not provide a
deterministic implementation. cuDNN benchmark and TF32 are enabled. Therefore:

- data folds can be reconstructed from the fixed split configuration;
- named training seeds and hyperparameters are recorded; and
- bit-for-bit predictions are not guaranteed even on the same hardware.

Timing, latency, memory, and incomplete FLOP traces are also environment
dependent. Custom Mamba/Triton/CUDA operations may not be counted by generic
profilers, so the stored complexity-status field must be read together with any
locally generated value.

## Repository-only checks

These checks do not require datasets:

```bash
pytest -q
ruff check .
```

Full comparator construction requires the external source setup. End-to-end
training additionally requires the locally prepared datasets and a CUDA-capable
GPU.

## Release hygiene

Before making a repository revision public:

- run tests and lint checks;
- dry-run every named profile;
- confirm only the six final protocol YAML files are present;
- keep raw data, crops, example images, checkpoints, third-party trees, and
  generated outputs out of version control;
- search tracked text for host-specific paths and usernames; and
- review current dataset and third-party terms.
