# SRDF-Mamba2 for cervical cytology image classification

This repository contains research code and final experiment configurations for
SRDF-Mamba2 (Shared-Route Directional Fusion with Mamba-2). The proposed network
processes two-dimensional morphology along four canonical raster directions,
realigns the route outputs, and combines them with a shared state-space mixer
and learned fusion.

The code addresses **cell- and object-centered cervical cytology image
classification**. It does not perform whole-slide analysis, lesion detection,
cell segmentation, specimen-level screening, or patient diagnosis. It is
research software, not a medical device, and has not been prospectively or
independently validated in a clinical workflow.

## What is included

- the `cervical_benchmark` Python package;
- the six final protocol configurations;
- fixed core, progressive, and controlled-removal run profiles;
- dataset, grouping, protocol-fairness, and result-processing utilities;
- unit tests;
- seven measured inference-cost profiles and their raw timing samples; and
- an addendum with aggregate experiment records and analysis metadata.

Raw or prepared datasets, example images, checkpoints, and full training outputs
are not included. The inference harness includes a limited frozen third-party
source snapshot with its license and provenance records. Local data and generated
outputs are excluded by `.gitignore`.

## Inference measurements and supplementary records

The [6 December 2026 measurements](measurements/2026-12-06/README_EN.md) cover
five single-model profiles and two three-model ensembles: Full and pretrained
MaxViT-T. [Timing samples](measurements/2026-12-06/timing_samples.csv) contain
100 paired CUDA-event and synchronized-host observations per condition. These
are seven measured conditions, not the full ten-condition panel.

The [dated inference harness](tools/inference_cost_20261206/README.md) records
the actual measurement sources and frozen model snapshot; the earlier
[preparation harness](tools/inference_cost/README_TR.md) is retained separately.
The [reproducibility addendum](reproducibility_addendum/README_EN.md) provides
aggregate experiment records, comparison tables and coverage information.

These profiles use fixed inputs and a specific hardware and software environment.
The Lite checkpoint was trained, but its identity with the checkpoint used for
primary accuracy results is not established. Exact reruns require separately
available checkpoints, inputs, and a compatible environment; they are not
self-contained in this repository. See the measurement documentation for the
protocol, provenance and remaining unmeasured conditions.

## Installation

The included setup script targets an NVIDIA GPU under WSL2. Python 3.12 and a
CUDA 12.8-compatible driver are required by the validated binary-wheel setup.
Native Linux users can reproduce the pinned stack manually, but
`scripts/setup_wsl.sh` intentionally stops outside WSL2.

From the repository root:

```bash
bash scripts/setup_wsl.sh
bash scripts/setup_vmamba_oflex.sh
source .cervicalenv/bin/activate
```

The default setup fetches the pinned MIT-licensed VMamba revision. It does not
vendor VMamba into this repository. The second command builds the pinned OFlex
CUDA extension used for the VMamba timing comparison.

MedMamba is optional because no license file was verified at the pinned
upstream commit. After independently reviewing the upstream terms, a user may
explicitly opt in:

```bash
SRDF_WITH_MEDMAMBA=1 bash scripts/setup_wsl.sh
```

or, for an existing environment:

```bash
bash setup_third_party.sh --with-medmamba
```

The full core model profile references MedMamba and therefore requires that
explicit step. MambaVision 1.2.0 is subject to the NVIDIA Source Code
License-NC. Review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before
installing or running the complete model panel.

## Provide datasets locally

Obtain every dataset from its official provider, review its terms, and keep it
outside version control. Point the configurations to one local root:

```bash
export CERVICAL_DATA_ROOT=/absolute/path/to/cervical-data
```

Expected local directories, official access links, and license cautions are
listed in [docs/DATASETS.md](docs/DATASETS.md). No data upload is required or
performed by the training profiles.

Validate the local catalogue and group assignments before training:

```bash
for config in configs/protocols/*.yaml; do
  cervical-check --config "$config"
done

python scripts/audit_dataset_grouping.py
```

Do not use `--allow-incomplete` for a final run.

## Run the configured experiments

Inspect commands without starting training:

```bash
python scripts/run_profile.py --profile standalone_core --dry-run
python scripts/run_profile.py --profile standalone_progressive --dry-run
python scripts/run_profile.py --profile standalone_ablation --dry-run
```

Run the fixed profiles:

```bash
python scripts/run_profile.py --profile standalone_core
python scripts/run_profile.py --profile standalone_progressive
python scripts/run_profile.py --profile standalone_ablation
```

Generated artifacts remain under `outputs/` and are ignored by Git. Local
post-processing can be run after the requested profiles are complete:

```bash
python scripts/postprocess_standalone.py
python scripts/audit_protocol_fairness.py \
  --results-root outputs/v2/standalone \
  --destination outputs/v2/protocol_fairness_audit
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the validated software
stack, fixed split/training behavior, determinism boundary, and release checks.

## Tests

Repository-only checks can be run without downloading datasets:

```bash
pytest -q
ruff check .
```

Constructing every comparator and running end-to-end training require the local
datasets and third-party setup described above.

## Limitations

- Public crop collections do not represent an uninterrupted clinical workflow.
- Grouping uses the strongest source identifier released by each provider; it
  must not be described as patient-level separation when patient identifiers
  are unavailable.
- Acquisition conditions, labels, and crop-generation rules differ across data
  sources.
- Custom CUDA operations are not guaranteed to be bitwise deterministic.
- Runtime and memory measurements are hardware- and software-stack-specific.

## Citation

Citation metadata will be added after the author list, article record, and
repository visibility have been approved. No `CITATION.cff` is included at this
stage.

## Repository license status

No repository-wide license has been selected yet. Until a `LICENSE` file is
added, no permission to reuse, modify, or redistribute the original project code
is granted by default. Dataset terms and third-party licenses are separate and
will not be changed by any future project-code license.
