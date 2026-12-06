# PlainMamba-L1 scratch comparator

The benchmark constructs the authors' L1 backbone at 224 × 224, with 24 layers of width 192, a 16-pixel patch stride, four direction-aware selective scans per layer, the extra depthwise convolution in layer 0, and a stochastic-depth rate of 0.2. The classifier averages the final normalized patch tokens and applies a 192-to-class linear head. The target dataset selects its output width. The frozen cervical protocol supplies the augmentation, objective, optimizer and stopping schedule.

## Source and compatibility changes

The authors released the classification model under Apache-2.0 at commit `0975a1d0d8bca50e7b85cf15e53de2a383ae12a0`. The original files, L1 config and license are in the sibling `plainmamba_upstream` directory. The core architecture is in `mmcls/plain_mamba_dev/models/plain_mamba`, the patch stem in `mmcls/plain_mamba_dev/models/modules/patch_embed.py`, and the token mean in `mmcls/plain_mamba_dev/models/necks/custom_avg_pooling.py`. Original SHA-256 digests are recorded in `upstream_digests.json`. [Authors' pinned release](https://github.com/ChenhongyiYang/PlainMamba/tree/0975a1d0d8bca50e7b85cf15e53de2a383ae12a0) · [BMVC paper](https://bmvc2024.org/proceedings/755/).

The adapted files retain the authors' convolutional stem, direction and inverse-permutation generation, summed selective scan outputs, residual blocks, layer order, pooling and parameter names. Framework registry decorators and MMClassification base classes were removed. The standalone wrapper implements the L1 config's classifier initialization and the linear head's child initialization. PyTorch supplies module lists, layer normalization and truncated normal initialization. The newer mamba-ssm package supplies RMSNorm at its renamed import path. The L1 configuration itself selects LayerNorm.

`compat.py` includes the original stochastic-depth and padding operators from MMCV v1.7.2, commit `4c01b026f0afa5a91a5f54aea313788da1e40f95`, with the registry decorators removed. It includes the original positional resizing operator from the authors' pinned MMClassification source. Their license is Apache-2.0. The MMCV license is in `MMCV-LICENSE`. [MMCV v1.7.2](https://github.com/open-mmlab/mmcv/tree/4c01b026f0afa5a91a5f54aea313788da1e40f95).

CUDA tensors take the same fused mamba-ssm selective scan operator as upstream. CPU tensors take mamba-ssm's reference recurrence. Padding, stochastic-depth sampling, scan input ordering and the bias supplied to selective scan follow the pinned code.

## Checkpoint verification

The authors publish an ImageNet-1K L1 checkpoint. Its 30,334,938 bytes have SHA-256 `d09d7e638099efc5ed58cfab737375758567b46a8004fd5954947a81060f19fe`. The compatibility check loads all 361 state entries strictly into the 1,000-class model and evaluates a deterministic synthetic 224 × 224 image on CPU. Each benchmark fold creates its own scratch model. The public checkpoint is used only for the compatibility check and resides outside the run release. [Pinned checkpoint](https://huggingface.co/ChenhongyiYang/PlainMamba/blob/7372078b5c5690b5cc14e680ce6e8fa6265cca0f/l1.pth).

`CPU_PREFLIGHT.json` records the environment, parameter counts, CPU forward and backward checks. GPU memory use and throughput require measurement on the target hardware.
