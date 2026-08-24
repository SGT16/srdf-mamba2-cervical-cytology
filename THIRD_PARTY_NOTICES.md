# Third-party software notices

This project depends on software maintained by other authors. Third-party code
is not relicensed by this repository, and no third-party source tree is
committed here. Each dependency remains subject to its own copyright and
license terms.

This file records the versions and license facts checked for the study setup. It
is not a substitute for reading the full upstream licenses.

## Source trees managed by the setup script

| Component | Pinned upstream revision | License status | Project use |
|---|---|---|---|
| VMamba | [MzeroMiko/VMamba](https://github.com/MzeroMiko/VMamba), commit [`2ed52ead062a51a64521ed3871d52914bf532876`](https://github.com/MzeroMiko/VMamba/commit/2ed52ead062a51a64521ed3871d52914bf532876) | [MIT License](https://github.com/MzeroMiko/VMamba/blob/2ed52ead062a51a64521ed3871d52914bf532876/LICENSE) | `vmamba_tiny` and the VMamba selective-scan kernel |
| MedMamba | [YubiaoYue/MedMamba](https://github.com/YubiaoYue/MedMamba), commit [`104beb3d641d67cef6f09b94ac299083d91bc417`](https://github.com/YubiaoYue/MedMamba/commit/104beb3d641d67cef6f09b94ac299083d91bc417) | **No license file or explicit software license was verified at this commit.** Absence of a license is not permission to copy, modify, or redistribute. | Optional `medmamba_s` comparator |

`setup_third_party.sh` clones VMamba at its exact commit by default. If
an existing checkout points to another commit, the script stops rather than
silently changing provenance.

MedMamba is not fetched by default. A user who has independently reviewed the
upstream repository may explicitly request it:

```bash
bash setup_third_party.sh --with-medmamba
```

or:

```bash
SRDF_WITH_MEDMAMBA=1 bash scripts/setup_wsl.sh
```

The full core profile references `medmamba_s` and therefore requires this
explicit step. MedMamba code is not included in this repository, and this
project makes no claim that upstream reuse or redistribution rights have been
granted.

## Local compatibility changes

After cloning, the setup script applies narrow compatibility edits and verifies
the expected original text before changing it.

For VMamba:

- deprecated `torch.cuda.amp.custom_fwd` and `custom_bwd` decorators are
  migrated to `torch.amp` with `device_type="cuda"`;
- the Mamba-2 layer-normalization and combined-SSD modules receive equivalent
  `torch.amp` decorator wrappers; and
- the legacy `timm.models.layers` import is changed to `timm.layers`.

For MedMamba, when explicitly requested:

- the legacy `timm.models.layers` import is changed to `timm.layers`.

These edits address current PyTorch/timm interfaces; they do not change the
declared architecture or load pretrained weights. They remain subject to the
respective upstream terms. VMamba's MIT copyright and permission notice must be
retained in any permitted copy or substantial portion.

## Installed model and CUDA dependencies

| Component | Version used | Applicable upstream terms |
|---|---:|---|
| MambaVision | 1.2.0 | [NVIDIA Source Code License-NC](https://pypi.org/project/mambavision/1.2.0/). Upstream pretrained weights are separately CC BY-NC-SA 4.0; the project configurations set `pretrained: false` and do not require them. |
| mamba-ssm | 2.3.2.post1 | [Apache License 2.0](https://github.com/state-spaces/mamba/blob/v2.3.2/LICENSE) |
| causal-conv1d | 1.6.2.post1 | [BSD 3-Clause License](https://github.com/Dao-AILab/causal-conv1d/blob/v1.6.2/LICENSE) |
| PyTorch / torchvision | 2.9.1 / 0.24.1 | External packages; consult the license files shipped by their distributions. |
| timm | 1.0.27 | External package; consult its distribution and [upstream repository](https://github.com/huggingface/pytorch-image-models). |

`scripts/setup_wsl.sh` applies an import-compatibility edit inside the locally
installed MambaVision environment for timm 1.0.27. No MambaVision source or
pretrained weight is redistributed here. Users are responsible for ensuring
that their intended use falls within the NVIDIA Source Code License-NC.

All remaining direct and transitive packages in `requirements.txt`, CUDA
libraries, and system tools are external works. Their installation does not
place them under any license later selected for this repository.

## Dataset terms are separate

Dataset images and annotations are not software dependencies and are not
included here. Their official sources and access cautions are listed in
[docs/DATASETS.md](docs/DATASETS.md). A dataset license does not license this
project's original code, and a future project-code license would not relicense
any dataset.

## Project-code license status

No repository-wide `LICENSE` file has been selected. Nothing in this notice
grants permission to reuse the project's original source code. This notice only
identifies external works and the terms under which their authors made them
available.
