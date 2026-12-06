"""PlainMamba-block comparator with the exact SRDF Full outer backbone.

This is a *backbone-matched adaptation*, not the original PlainMamba-L1 model:
Full's stem, stage widths/depths, position embeddings, downsample, norm and
head are unchanged; only its ten directional blocks are replaced by the
upstream PlainMamba-L1 layer. The unchanged components are initialized before
the replacement so a matched seed preserves their Full initialization.
"""
from __future__ import annotations

import torch
from torch import nn

from cervical_benchmark.models import SRDFHierarchicalClassifier
from plainmamba_l1.plain_mamba_layer import PlainMambaLayer

MODEL_KEY = 'srdf_plainmamba_matched'
UPSTREAM_COMMIT = '0975a1d0d8bca50e7b85cf15e53de2a383ae12a0'


class PlainMambaGridBlock(nn.Module):
    """Use the pinned upstream layer on the Full stage's fixed token grid."""

    def __init__(self, dim: int, grid_size: int, *, with_dwconv: bool):
        super().__init__()
        self.grid_size = grid_size
        self.layer = PlainMambaLayer(
            embed_dims=dim,
            use_rms_norm=False,
            with_dwconv=with_dwconv,
            drop_path_rate=0.0,
            mamba_cfg={
                'd_state': 16,
                'expand': 2,
                'conv_size': 7,
                'dt_init': 'random',
                'conv_bias': True,
                'bias': True,
                'default_hw_shape': (grid_size, grid_size),
            },
        )
        # Match the original L1 ImageClassifier/MMCV initialization on the
        # replaced block only. Full's own stem/head are never reinitialized.
        for module in self.layer.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.grid_size * self.grid_size:
            raise ValueError(f'Expected B,{self.grid_size ** 2},C tokens')
        return self.layer(x, (self.grid_size, self.grid_size))

    def reset_direction_statistics(self) -> None:
        pass

    def direction_statistics(self) -> None:
        return None


def create_matched_model(num_classes: int, image_size: int = 224,
                         pretrained: bool = False) -> nn.Module:
    if pretrained:
        raise ValueError('The matched PlainMamba control is scratch-trained')
    if num_classes < 1 or image_size < 16 or image_size % 16:
        raise ValueError('Expected a positive class count and image size divisible by 16')
    # Exactly the Full constructor and initialization sequence are retained;
    # only after that are the ten SRDF directional blocks substituted.
    model = SRDFHierarchicalClassifier(
        mixer_version=2, num_classes=num_classes, image_size=image_size,
        compact_routes=False,
    )
    stage1 = nn.ModuleList([
        PlainMambaGridBlock(128, model.stage1_grid, with_dwconv=(index == 0))
        for index in range(2)
    ])
    stage2 = nn.ModuleList([
        PlainMambaGridBlock(384, model.stage2_grid, with_dwconv=False)
        for _ in range(8)
    ])
    model.stage1, model.stage2 = stage1, stage2
    return model


def install(train_module) -> None:
    """Register the new comparator without changing the frozen base package."""
    original = train_module.create_model

    def create(model_name: str, num_classes: int, image_size: int, pretrained=False):
        if model_name != MODEL_KEY:
            return original(model_name, num_classes, image_size, pretrained=pretrained)
        model = create_matched_model(num_classes, image_size, pretrained)
        return model, {
            'model_name': MODEL_KEY,
            'family': 'matched_visual_ssm',
            'implementation': 'SRDF Full backbone with adapted upstream PlainMamba-L1 layers',
            'pretrained': False,
            'publication_name': 'SRDF backbone-matched PlainMamba',
            'source': {'repository': 'https://github.com/ChenhongyiYang/PlainMamba',
                       'revision': UPSTREAM_COMMIT, 'initialization': 'scratch'},
            'notes': ('Full stem, 128/384-wide 2/8-stage hierarchy, downsample, positional '
                      'embeddings, norm and classifier retained. Each SRDF directional block '
                      'replaced by upstream PlainMamba-L1 layer; no stochastic depth; first '
                      'layer includes the upstream L1 optional depthwise convolution.'),
        }

    train_module.create_model = create
