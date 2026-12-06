from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import importlib
from pathlib import Path
import sys
import types

import torch
from torch import nn


@dataclass(frozen=True)
class ModelSpec:
    family: str
    implementation: str
    pretrained_name: str | None = None
    notes: str = ""
    taxonomy: str = ""
    literature_rank: int = 999
    paper_url: str = ""
    publication_name: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "vgg16": ModelSpec(
        "cnn",
        "vgg16.tv_in1k",
        taxonomy="classical CNN",
        literature_rank=2,
        paper_url="https://arxiv.org/abs/1409.1556",
    ),
    "resnet50": ModelSpec(
        "cnn",
        "resnet50.tv2_in1k",
        taxonomy="residual CNN",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/1512.03385",
    ),
    "densenet121": ModelSpec(
        "cnn",
        "densenet121.tv_in1k",
        taxonomy="densely connected CNN",
        literature_rank=3,
        paper_url="https://arxiv.org/abs/1608.06993",
    ),
    "efficientnet_b0": ModelSpec(
        "cnn",
        "efficientnet_b0.ra_in1k",
        taxonomy="compound-scaled CNN",
        literature_rank=4,
        paper_url="https://arxiv.org/abs/1905.11946",
    ),
    "vit_small_patch16_224": ModelSpec(
        "transformer",
        "vit_small_patch16_224.augreg_in21k_ft_in1k",
        taxonomy="canonical transformer",
        literature_rank=2,
        paper_url="https://arxiv.org/abs/2010.11929",
    ),
    "vit_base_patch16_224": ModelSpec(
        "transformer",
        "vit_base_patch16_224.augreg_in21k_ft_in1k",
        taxonomy="canonical transformer",
        literature_rank=2,
        paper_url="https://arxiv.org/abs/2010.11929",
    ),
    "deit_small_patch16_224": ModelSpec(
        "transformer",
        "deit_small_patch16_224.fb_in1k",
        taxonomy="data-efficient transformer",
        literature_rank=3,
        paper_url="https://arxiv.org/abs/2012.12877",
    ),
    "deit3_small_patch16_224": ModelSpec(
        "transformer",
        "deit3_small_patch16_224.fb_in22k_ft_in1k",
        taxonomy="data-efficient transformer",
        literature_rank=3,
        paper_url="https://arxiv.org/abs/2204.07118",
    ),
    "swin_tiny_patch4_window7_224": ModelSpec(
        "transformer",
        "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
        taxonomy="hierarchical window transformer",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2103.14030",
    ),
    "swinv2_cr_tiny_224": ModelSpec(
        "transformer",
        "swinv2_cr_tiny_ns_224.sw_in1k",
        taxonomy="hierarchical window transformer",
        literature_rank=5,
        paper_url="https://arxiv.org/abs/2111.09883",
    ),
    "pvt_v2_b2": ModelSpec(
        "transformer",
        "pvt_v2_b2.in1k",
        taxonomy="pyramid transformer",
        literature_rank=4,
        paper_url="https://arxiv.org/abs/2106.13797",
    ),
    "cait_s24_224": ModelSpec(
        "transformer",
        "cait_s24_224.fb_dist_in1k",
        taxonomy="deep class-attention transformer",
        literature_rank=6,
        paper_url="https://arxiv.org/abs/2103.17239",
    ),
    "maxvit_tiny_tf_224": ModelSpec(
        "transformer",
        "maxvit_tiny_tf_224.in1k",
        taxonomy="multi-axis hybrid transformer",
        literature_rank=5,
        paper_url="https://arxiv.org/abs/2204.01697",
    ),
    "hiera_tiny_224": ModelSpec(
        "transformer",
        "hiera_tiny_224.mae_in1k_ft_in1k",
        taxonomy="modern hierarchical transformer",
        literature_rank=8,
        paper_url="https://arxiv.org/abs/2306.00989",
    ),
    "convnext_tiny": ModelSpec(
        "cnn",
        "convnext_tiny.fb_in1k",
        taxonomy="MetaFormer-style ConvNet",
        literature_rank=5,
        paper_url="https://arxiv.org/abs/2201.03545",
    ),
    "poolformer_s12": ModelSpec(
        "metaformer",
        "poolformer_s12.sail_in1k",
        taxonomy="strict MetaFormer baseline",
        literature_rank=2,
        paper_url="https://arxiv.org/abs/2111.11418",
    ),
    "poolformer_s24": ModelSpec(
        "metaformer",
        "poolformer_s24.sail_in1k",
        taxonomy="strict MetaFormer baseline",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2111.11418",
    ),
    "poolformerv2_s12": ModelSpec(
        "metaformer",
        "poolformerv2_s12.sail_in1k",
        taxonomy="strict MetaFormer baseline",
        literature_rank=5,
        paper_url="https://arxiv.org/abs/2210.13452",
    ),
    "convnextv2_tiny": ModelSpec(
        "metaformer",
        "convnextv2_tiny.fcmae_ft_in1k",
        taxonomy="MetaFormer-style ConvNet",
        literature_rank=3,
        paper_url="https://arxiv.org/abs/2301.00808",
    ),
    "convformer_s18": ModelSpec(
        "metaformer",
        "convformer_s18.sail_in1k",
        taxonomy="strict MetaFormer baseline",
        literature_rank=7,
        paper_url="https://arxiv.org/abs/2210.13452",
    ),
    "caformer_s18": ModelSpec(
        "metaformer",
        "caformer_s18.sail_in1k",
        taxonomy="strict MetaFormer baseline",
        literature_rank=4,
        paper_url="https://arxiv.org/abs/2210.13452",
    ),
    "efficientformerv2_s0": ModelSpec(
        "metaformer",
        "efficientformerv2_s0.snap_dist_in1k",
        taxonomy="mobile MetaFormer-style hybrid",
        literature_rank=6,
        paper_url="https://arxiv.org/abs/2212.08059",
    ),
    "fastvit_t8": ModelSpec(
        "metaformer",
        "fastvit_t8.apple_in1k",
        taxonomy="reparameterized MetaFormer-style hybrid",
        literature_rank=8,
        paper_url="https://arxiv.org/abs/2303.14189",
    ),
    "inception_next_tiny": ModelSpec(
        "metaformer",
        "inception_next_tiny.sail_in1k",
        taxonomy="MetaFormer-style modern ConvNet",
        literature_rank=9,
        paper_url="https://arxiv.org/abs/2303.16900",
    ),
    "vision_mamba2_tiny": ModelSpec(
        "mamba2",
        "custom VisionMamba/Mamba2",
        notes="Patch tokens; alternating forward/reverse scan; no vision pretraining.",
        taxonomy="state-space model",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2405.21060",
    ),
    "vision_mamba2_small": ModelSpec(
        "mamba2",
        "custom VisionMamba/Mamba2",
        notes="Parameter-matched small model; alternating forward/reverse scan.",
        taxonomy="state-space model",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2405.21060",
    ),
    "medmamba_s": ModelSpec(
        "mamba_baseline",
        "official MedMamba-S",
        taxonomy="medical visual state-space model",
        literature_rank=3,
        paper_url="https://arxiv.org/abs/2403.03849",
    ),
    "mambavision_tiny": ModelSpec(
        "mamba_baseline",
        "official NVIDIA MambaVision-T",
        taxonomy="hybrid Mamba-Transformer vision backbone",
        literature_rank=2,
        paper_url="https://arxiv.org/abs/2407.08083",
    ),
    "vmamba_tiny": ModelSpec(
        "mamba_baseline",
        "official VMamba-Tiny (VSSM)",
        taxonomy="2-D selective-scan visual state-space model",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2401.10166",
    ),
}


SRDF_LEVELS = {
    "a0_routes": "four canonical routes without a state-space mixer; inverse alignment and arithmetic-mean aggregation",
    "a1_mean": "four shared full-width routes with arithmetic-mean fusion",
    "a2_diremb": "A1 plus learned direction embeddings",
    "a3_gate": "A2 plus token-wise direction-aware softmax fusion",
    "a4_local": "A3 plus a depthwise 3x3 local mixer",
    "a5_hier": "A4 plus a two-stage 28x28-to-14x14 visual hierarchy",
    "a6_compact": "A5 plus quarter-width route computation",
    "a7_fast": "A6 with stage depths reduced from 2+8 to 1+6",
}

SRDF_A5_CONTROLS = {
    "b1_single_route": "A5 backbone with only the left-to-right route",
    "b2_independent_mixers": "A5 backbone with one independent Mamba-2 mixer per route",
    "b3_mean_fusion": "A5 backbone with arithmetic-mean route fusion",
    "b4_no_local_mixer": "A5 backbone without the depthwise 3x3 local mixer",
    "b5_no_direction_embeddings": (
        "A5 backbone without learned direction embeddings; all other A5 settings fixed"
    ),
    "b6_independent_mean": "A5 backbone with four independent Mamba-2 route mixers and arithmetic-mean fusion",
}

SRDF_PUBLICATION_NAMES = {
    "a0_routes": "SRDF-Routes-Only",
    "a1_mean": "SRDF-Single-Mean",
    "a2_diremb": "SRDF-Single-DirEmb",
    "a3_gate": "SRDF-Single-Gated",
    "a4_local": "SRDF-Single-Local",
    "a5_hier": "SRDF-Mamba2-Full",
    "a6_compact": "SRDF-Mamba2-Compact",
    "a7_fast": "SRDF-Mamba2-Lite",
    "b1_single_route": "SRDF-Full-SingleRoute",
    "b2_independent_mixers": "SRDF-Full-IndependentMixers",
    "b3_mean_fusion": "SRDF-Full-MeanFusion",
    "b4_no_local_mixer": "SRDF-Full-NoLocal",
    "b5_no_direction_embeddings": "SRDF-Full-NoRouteEmbedding",
    "b6_independent_mean": "SRDF-Full-IndependentMean",
}

for _level, _description in SRDF_LEVELS.items():
    _name = f"srdf_mamba2_{_level}"
    MODEL_REGISTRY[_name] = ModelSpec(
        "proposed",
        f"SRDF-Mamba2-{_level.replace('_', '-').upper()}",
        notes=_description,
        taxonomy="VMamba-inspired shared-route direction-fusion visual SSM",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2405.21060",
        publication_name=SRDF_PUBLICATION_NAMES.get(_level, ""),
    )

for _level, _description in SRDF_A5_CONTROLS.items():
    _name = f"srdf_mamba2_{_level}"
    MODEL_REGISTRY[_name] = ModelSpec(
        "proposed",
        f"SRDF-Mamba2-{_level.replace('_', '-').upper()}",
        notes=_description,
        taxonomy="controlled fixed-A5-backbone component analysis",
        literature_rank=1,
        paper_url="https://arxiv.org/abs/2405.21060",
        publication_name=SRDF_PUBLICATION_NAMES[_level],
    )


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MambaVisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        mixer_factory,
        reverse: bool,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.reverse = reverse
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = mixer_factory()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.norm1(x)
        if self.reverse:
            residual = residual.flip(1)
        residual = self.mixer(residual)
        if self.reverse:
            residual = residual.flip(1)
        x = x + residual
        return x + self.mlp(self.norm2(x))


class VisionMambaClassifier(nn.Module):
    def __init__(
        self,
        mixer_version: int,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 192,
        depth: int = 12,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        try:
            if mixer_version != 2:
                raise ValueError(f"Only Mamba-2 is supported, received version {mixer_version}")
            from mamba_ssm import Mamba2

            mixer_factory = partial(
                Mamba2, d_model=dim, d_state=64, d_conv=4, expand=2, headdim=64
            )
        except ImportError as exc:
            raise RuntimeError(
                "mamba-ssm is unavailable. Run inside WSL using scripts/setup_wsl.sh."
            ) from exc

        grid_size = image_size // patch_size
        num_patches = grid_size**2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                MambaVisionBlock(
                    dim, mixer_factory=mixer_factory, reverse=bool(index % 2), dropout=dropout
                )
                for index in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        # Mamba's A/dt parameters have specialized initializations. Applying a
        # generic recursive initializer here would silently destroy them.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


class MultiDirectionalMambaBlock(nn.Module):
    """Shared four-route mixer with inverse scan alignment and learned fusion."""

    def __init__(
        self,
        dim: int,
        grid_size: int,
        mixer_factory,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = mixer_factory()
        self.direction_embeddings = nn.Parameter(torch.zeros(1, 4, 1, dim))
        self.direction_bias = nn.Parameter(torch.zeros(1, 4, 1))
        self.direction_score = nn.Linear(dim, 1, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout)
        nn.init.trunc_normal_(self.direction_embeddings, std=0.02)
        self._direction_sum: torch.Tensor | None = None
        self._direction_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        height = width = self.grid_size
        if length != height * width:
            raise ValueError(f"Expected {height * width} tokens, received {length}")
        grid = self.norm1(x).reshape(batch, height, width, dim)

        # Canonical routes: left->right, right->left, top->bottom, bottom->top.
        route_grids = (
            grid,
            grid.flip(2),
            grid.transpose(1, 2),
            grid.flip(1).transpose(1, 2),
        )
        routes = torch.stack([route.reshape(batch, length, dim) for route in route_grids], dim=1)
        routes = routes + self.direction_embeddings

        # One shared model call: directions are packed into the batch dimension.
        mixed = self.mixer(routes.reshape(batch * 4, length, dim)).reshape(
            batch, 4, length, dim
        )
        mixed_grids = mixed.reshape(batch, 4, height, width, dim)
        aligned = torch.stack(
            (
                mixed_grids[:, 0],
                mixed_grids[:, 1].flip(2),
                mixed_grids[:, 2].transpose(1, 2),
                mixed_grids[:, 3].transpose(1, 2).flip(1),
            ),
            dim=1,
        ).reshape(batch, 4, length, dim)
        gate_logits = self.direction_score(aligned).squeeze(-1) + self.direction_bias
        gates = gate_logits.softmax(dim=1).unsqueeze(-1)
        if not self.training:
            batch_mean = gates.detach().mean(dim=(0, 2, 3)).float().cpu()
            self._direction_sum = (
                batch_mean if self._direction_sum is None else self._direction_sum + batch_mean
            )
            self._direction_count += 1
        fused = (aligned * gates).sum(dim=1)
        x = x + fused
        return x + self.mlp(self.norm2(x))

    def reset_direction_statistics(self) -> None:
        self._direction_sum = None
        self._direction_count = 0

    def direction_statistics(self) -> torch.Tensor | None:
        if self._direction_sum is None or self._direction_count == 0:
            return None
        return self._direction_sum / self._direction_count


class MultiDirectionalVisionMambaClassifier(nn.Module):
    def __init__(
        self,
        mixer_version: int,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 320,
        depth: int = 12,
    ) -> None:
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if mixer_version != 2:
            raise ValueError(f"Only Mamba-2 is supported, received version {mixer_version}")
        from mamba_ssm import Mamba2

        mixer_factory = partial(
            Mamba2, d_model=dim, d_state=64, d_conv=4, expand=2, headdim=64
        )
        grid_size = image_size // patch_size
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size**2, dim))
        self.blocks = nn.ModuleList(
            [
                MultiDirectionalMambaBlock(dim, grid_size, mixer_factory=mixer_factory)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def reset_direction_statistics(self) -> None:
        for block in self.blocks:
            block.reset_direction_statistics()

    def direction_statistics(self) -> dict[str, object]:
        per_block = [block.direction_statistics() for block in self.blocks]
        available = [value for value in per_block if value is not None]
        if not available:
            return {}
        stacked = torch.stack(available)
        names = ["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"]
        return {
            "overall": {name: float(value) for name, value in zip(names, stacked.mean(0), strict=True)},
            "per_block": [
                {name: float(value) for name, value in zip(names, row, strict=True)}
                for row in stacked
            ],
        }


def _srdf_mixer_factory(mixer_version: int, dim: int):
    """Create a matched SISO mixer for the clean SRDF ablation hierarchy."""

    headdim = 64 if dim % 64 == 0 else 32
    if dim % headdim:
        raise ValueError(f"SRDF route dimension {dim} must be divisible by {headdim}")
    if mixer_version != 2:
        raise ValueError(f"Only Mamba-2 is supported, received version {mixer_version}")
    from mamba_ssm import Mamba2

    return partial(Mamba2, d_model=dim, d_state=64, d_conv=4, expand=2, headdim=headdim)


class SRDFDirectionalBlock(nn.Module):
    """Four shared routes with independently switchable ablation components."""

    def __init__(
        self,
        dim: int,
        grid_size: int,
        mixer_factory,
        *,
        use_direction_embeddings: bool,
        fusion_mode: str,
        use_local_mixer: bool,
        use_state_mixer: bool = True,
        route_mode: str = "four",
        share_mixer_across_routes: bool = True,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"mean", "gate"}:
            raise ValueError("fusion_mode must be 'mean' or 'gate'")
        if route_mode not in {"single_lr", "four"}:
            raise ValueError("route_mode must be 'single_lr' or 'four'")
        self.grid_size = grid_size
        self.fusion_mode = fusion_mode
        self.route_mode = route_mode
        self.num_routes = 1 if route_mode == "single_lr" else 4
        self.use_state_mixer = use_state_mixer
        self.share_mixer_across_routes = share_mixer_across_routes
        self.norm1 = nn.LayerNorm(dim)
        self.local_mixer = (
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            if use_local_mixer
            else None
        )
        if not use_state_mixer:
            self.mixer = None
            self.mixers = None
        elif share_mixer_across_routes:
            self.mixer = mixer_factory()
            self.mixers = None
        else:
            self.mixer = None
            self.mixers = nn.ModuleList([mixer_factory() for _ in range(self.num_routes)])
        if use_direction_embeddings:
            self.direction_embeddings = nn.Parameter(torch.zeros(1, self.num_routes, 1, dim))
            nn.init.trunc_normal_(self.direction_embeddings, std=0.02)
        else:
            self.register_parameter("direction_embeddings", None)
        if fusion_mode == "gate":
            self.direction_bias = nn.Parameter(torch.zeros(1, self.num_routes, 1))
            self.direction_score = nn.Linear(dim, 1, bias=False)
        else:
            self.register_parameter("direction_bias", None)
            self.direction_score = None
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout)
        self._direction_sum: torch.Tensor | None = None
        self._direction_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        height = width = self.grid_size
        if length != height * width:
            raise ValueError(f"Expected {height * width} tokens, received {length}")
        normalized = self.norm1(x)
        grid = normalized.reshape(batch, height, width, dim)
        local = None
        if self.local_mixer is not None:
            local = self.local_mixer(grid.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        route_grids = (grid,) if self.route_mode == "single_lr" else (
            grid,
            grid.flip(2),
            grid.transpose(1, 2),
            grid.flip(1).transpose(1, 2),
        )
        routes = torch.stack(
            [route.reshape(batch, length, dim) for route in route_grids], dim=1
        )
        if self.direction_embeddings is not None:
            routes = routes + self.direction_embeddings
        if not self.use_state_mixer:
            mixed = routes
        elif self.mixer is not None:
            mixed = self.mixer(
                routes.reshape(batch * self.num_routes, length, dim)
            ).reshape(batch, self.num_routes, length, dim)
        else:
            assert self.mixers is not None
            mixed = torch.stack(
                [mixer(routes[:, index]) for index, mixer in enumerate(self.mixers)],
                dim=1,
            )
        mixed_grids = mixed.reshape(batch, self.num_routes, height, width, dim)
        if self.route_mode == "single_lr":
            aligned = mixed_grids.reshape(batch, 1, length, dim)
        else:
            aligned = torch.stack(
                (
                    mixed_grids[:, 0],
                    mixed_grids[:, 1].flip(2),
                    mixed_grids[:, 2].transpose(1, 2),
                    mixed_grids[:, 3].transpose(1, 2).flip(1),
                ),
                dim=1,
            ).reshape(batch, 4, length, dim)
        if self.fusion_mode == "mean":
            gates = torch.full(
                (batch, self.num_routes, length, 1),
                1.0 / self.num_routes,
                dtype=aligned.dtype,
                device=aligned.device,
            )
        else:
            assert self.direction_score is not None and self.direction_bias is not None
            gate_logits = self.direction_score(aligned).squeeze(-1) + self.direction_bias
            gates = gate_logits.softmax(dim=1).unsqueeze(-1)
        if not self.training:
            batch_mean = gates.detach().mean(dim=(0, 2, 3)).float().cpu()
            self._direction_sum = (
                batch_mean if self._direction_sum is None else self._direction_sum + batch_mean
            )
            self._direction_count += 1
        fused = (aligned * gates).sum(dim=1)
        x = x + fused
        if local is not None:
            x = x + local
        return x + self.mlp(self.norm2(x))

    def reset_direction_statistics(self) -> None:
        self._direction_sum = None
        self._direction_count = 0

    def direction_statistics(self) -> torch.Tensor | None:
        if self._direction_sum is None or self._direction_count == 0:
            return None
        return self._direction_sum / self._direction_count


class SRDFSingleStageClassifier(nn.Module):
    """A0-A4 single-stage SRDF build-up models."""

    def __init__(
        self,
        mixer_version: int,
        level: str,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 320,
        depth: int = 12,
    ) -> None:
        super().__init__()
        options = {
            "a0_routes": (False, False, "mean", False),
            "a1_mean": (True, False, "mean", False),
            "a2_diremb": (True, True, "mean", False),
            "a3_gate": (True, True, "gate", False),
            "a4_local": (True, True, "gate", True),
        }
        if level not in options:
            raise ValueError(f"Unsupported single-stage SRDF level: {level}")
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        use_state_mixer, use_embeddings, fusion_mode, use_local = options[level]
        grid_size = image_size // patch_size
        mixer_factory = (
            _srdf_mixer_factory(mixer_version, dim) if use_state_mixer else None
        )
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size**2, dim))
        self.blocks = nn.ModuleList(
            [
                SRDFDirectionalBlock(
                    dim,
                    grid_size,
                    mixer_factory,
                    use_direction_embeddings=use_embeddings,
                    fusion_mode=fusion_mode,
                    use_local_mixer=use_local,
                    use_state_mixer=use_state_mixer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def reset_direction_statistics(self) -> None:
        for block in self.blocks:
            block.reset_direction_statistics()

    def direction_statistics(self) -> dict[str, object]:
        return _collect_direction_statistics(list(self.blocks))


def _collect_direction_statistics(blocks: list[nn.Module]) -> dict[str, object]:
    per_block = [block.direction_statistics() for block in blocks]
    available = [value for value in per_block if value is not None]
    if not available:
        return {}
    stacked = torch.stack(available)
    all_names = ["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"]
    route_count = int(stacked.shape[-1])
    if route_count < 1 or route_count > len(all_names):
        raise ValueError(f"Unexpected number of directional routes: {route_count}")
    names = all_names[:route_count]
    return {
        "overall": {
            name: float(value) for name, value in zip(names, stacked.mean(0), strict=True)
        },
        "per_block": [
            {name: float(value) for name, value in zip(names, row, strict=True)}
            for row in stacked
        ],
    }


def _compact_mixer_factory(mixer_version: int, dim: int):
    """Create a small shared SSM used by all four visual scan routes."""
    headdim = 64 if dim % 64 == 0 else 32
    if dim % headdim:
        raise ValueError(f"Compact route dimension {dim} must be divisible by {headdim}")
    if mixer_version != 2:
        raise ValueError(f"Only Mamba-2 is supported, received version {mixer_version}")
    from mamba_ssm import Mamba2

    return partial(Mamba2, d_model=dim, d_state=64, d_conv=4, expand=2, headdim=headdim)


class CompactMultiDirectionalMambaBlock(nn.Module):
    """Four full spatial routes with quarter-width shared SSM computation."""

    def __init__(
        self,
        dim: int,
        grid_size: int,
        mixer_factory,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % 4:
            raise ValueError("dim must be divisible by four for compact directional routing")
        self.grid_size = grid_size
        self.route_dim = dim // 4
        self.norm1 = nn.LayerNorm(dim)
        self.local_mixer = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.route_projection = nn.Linear(dim, self.route_dim, bias=False)
        self.mixer = mixer_factory()
        self.direction_embeddings = nn.Parameter(torch.zeros(1, 4, 1, self.route_dim))
        self.direction_bias = nn.Parameter(torch.zeros(1, 4, 1))
        self.direction_score = nn.Linear(self.route_dim, 1, bias=False)
        self.fusion = nn.Linear(self.route_dim * 4, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout)
        nn.init.trunc_normal_(self.direction_embeddings, std=0.02)
        self._direction_sum: torch.Tensor | None = None
        self._direction_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        height = width = self.grid_size
        if length != height * width:
            raise ValueError(f"Expected {height * width} tokens, received {length}")
        normalized = self.norm1(x)
        grid = normalized.reshape(batch, height, width, dim)
        local = self.local_mixer(grid.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        projected = self.route_projection(grid)
        route_grids = (
            projected,
            projected.flip(2),
            projected.transpose(1, 2),
            projected.flip(1).transpose(1, 2),
        )
        routes = torch.stack([route.reshape(batch, length, -1) for route in route_grids], dim=1)
        routes = routes + self.direction_embeddings
        mixed = self.mixer(routes.reshape(batch * 4, length, self.route_dim)).reshape(
            batch, 4, length, self.route_dim
        )
        mixed_grids = mixed.reshape(batch, 4, height, width, self.route_dim)
        aligned = torch.stack(
            (
                mixed_grids[:, 0],
                mixed_grids[:, 1].flip(2),
                mixed_grids[:, 2].transpose(1, 2),
                mixed_grids[:, 3].transpose(1, 2).flip(1),
            ),
            dim=1,
        ).reshape(batch, 4, length, self.route_dim)
        gate_logits = self.direction_score(aligned).squeeze(-1) + self.direction_bias
        gates = gate_logits.softmax(dim=1).unsqueeze(-1)
        if not self.training:
            batch_mean = gates.detach().mean(dim=(0, 2, 3)).float().cpu()
            self._direction_sum = (
                batch_mean if self._direction_sum is None else self._direction_sum + batch_mean
            )
            self._direction_count += 1
        # Multiplication by four keeps the initial feature scale unchanged when gates are uniform.
        concatenated = (aligned * gates * 4.0).permute(0, 2, 1, 3).reshape(batch, length, dim)
        x = x + local + self.fusion(concatenated)
        return x + self.mlp(self.norm2(x))

    def reset_direction_statistics(self) -> None:
        self._direction_sum = None
        self._direction_count = 0

    def direction_statistics(self) -> torch.Tensor | None:
        if self._direction_sum is None or self._direction_count == 0:
            return None
        return self._direction_sum / self._direction_count


class HierarchicalMultiDirectionalVisionMambaClassifier(nn.Module):
    """Fine-grained convolutional stem followed by efficient multi-scale visual SSM stages."""

    def __init__(
        self,
        mixer_version: int,
        num_classes: int,
        image_size: int = 224,
        stage1_dim: int = 128,
        stage2_dim: int = 384,
        stage1_depth: int = 2,
        stage2_depth: int = 8,
    ) -> None:
        super().__init__()
        if image_size % 16:
            raise ValueError("image_size must be divisible by 16")
        self.stage1_grid = image_size // 8
        self.stage2_grid = image_size // 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, stage1_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage1_dim),
            nn.GELU(),
        )
        stage1_factory = _compact_mixer_factory(mixer_version, stage1_dim // 4)
        stage2_factory = _compact_mixer_factory(mixer_version, stage2_dim // 4)
        self.stage1_pos = nn.Parameter(
            torch.zeros(1, self.stage1_grid**2, stage1_dim)
        )
        self.stage1 = nn.ModuleList(
            [
                CompactMultiDirectionalMambaBlock(
                    stage1_dim, self.stage1_grid, mixer_factory=stage1_factory
                )
                for _ in range(stage1_depth)
            ]
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(stage1_dim, stage2_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage2_dim),
            nn.GELU(),
        )
        self.stage2_pos = nn.Parameter(
            torch.zeros(1, self.stage2_grid**2, stage2_dim)
        )
        self.stage2 = nn.ModuleList(
            [
                CompactMultiDirectionalMambaBlock(
                    stage2_dim, self.stage2_grid, mixer_factory=stage2_factory
                )
                for _ in range(stage2_depth)
            ]
        )
        self.norm = nn.LayerNorm(stage2_dim)
        self.head = nn.Linear(stage2_dim, num_classes)
        nn.init.trunc_normal_(self.stage1_pos, std=0.02)
        nn.init.trunc_normal_(self.stage2_pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = x.flatten(2).transpose(1, 2) + self.stage1_pos
        for block in self.stage1:
            x = block(x)
        batch = x.shape[0]
        x = x.transpose(1, 2).reshape(
            batch, -1, self.stage1_grid, self.stage1_grid
        )
        x = self.downsample(x).flatten(2).transpose(1, 2) + self.stage2_pos
        for block in self.stage2:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def _directional_blocks(self) -> list[CompactMultiDirectionalMambaBlock]:
        return list(self.stage1) + list(self.stage2)

    def reset_direction_statistics(self) -> None:
        for block in self._directional_blocks():
            block.reset_direction_statistics()

    def direction_statistics(self) -> dict[str, object]:
        per_block = [block.direction_statistics() for block in self._directional_blocks()]
        available = [value for value in per_block if value is not None]
        if not available:
            return {}
        stacked = torch.stack(available)
        names = ["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"]
        return {
            "overall": {
                name: float(value) for name, value in zip(names, stacked.mean(0), strict=True)
            },
            "per_block": [
                {name: float(value) for name, value in zip(names, row, strict=True)}
                for row in stacked
            ],
        }


class SRDFHierarchicalClassifier(nn.Module):
    """Clean A5-A7 hierarchy using a matched Mamba-2 SISO state size."""

    def __init__(
        self,
        mixer_version: int,
        num_classes: int,
        image_size: int = 224,
        *,
        compact_routes: bool,
        use_direction_embeddings: bool = True,
        fusion_mode: str = "gate",
        use_local_mixer: bool = True,
        route_mode: str = "four",
        share_mixer_across_routes: bool = True,
        stage1_dim: int = 128,
        stage2_dim: int = 384,
        stage1_depth: int = 2,
        stage2_depth: int = 8,
    ) -> None:
        super().__init__()
        if image_size % 16:
            raise ValueError("image_size must be divisible by 16")
        self.stage1_grid = image_size // 8
        self.stage2_grid = image_size // 16
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, stage1_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage1_dim),
            nn.GELU(),
        )
        self.stage1_pos = nn.Parameter(torch.zeros(1, self.stage1_grid**2, stage1_dim))
        self.stage2_pos = nn.Parameter(torch.zeros(1, self.stage2_grid**2, stage2_dim))
        self.stage1 = self._make_stage(
            mixer_version,
            stage1_dim,
            self.stage1_grid,
            stage1_depth,
            compact_routes,
            use_direction_embeddings,
            fusion_mode,
            use_local_mixer,
            route_mode,
            share_mixer_across_routes,
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(stage1_dim, stage2_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stage2_dim),
            nn.GELU(),
        )
        self.stage2 = self._make_stage(
            mixer_version,
            stage2_dim,
            self.stage2_grid,
            stage2_depth,
            compact_routes,
            use_direction_embeddings,
            fusion_mode,
            use_local_mixer,
            route_mode,
            share_mixer_across_routes,
        )
        self.norm = nn.LayerNorm(stage2_dim)
        self.head = nn.Linear(stage2_dim, num_classes)
        nn.init.trunc_normal_(self.stage1_pos, std=0.02)
        nn.init.trunc_normal_(self.stage2_pos, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _make_stage(
        mixer_version: int,
        dim: int,
        grid_size: int,
        depth: int,
        compact_routes: bool,
        use_direction_embeddings: bool,
        fusion_mode: str,
        use_local_mixer: bool,
        route_mode: str,
        share_mixer_across_routes: bool,
    ) -> nn.ModuleList:
        if compact_routes:
            if dim % 4:
                raise ValueError("Compact SRDF stage dimensions must be divisible by four")
            mixer_factory = _srdf_mixer_factory(mixer_version, dim // 4)
            return nn.ModuleList(
                [
                    CompactMultiDirectionalMambaBlock(
                        dim,
                        grid_size,
                        mixer_factory=mixer_factory,
                    )
                    for _ in range(depth)
                ]
            )
        mixer_factory = _srdf_mixer_factory(mixer_version, dim)
        return nn.ModuleList(
            [
                SRDFDirectionalBlock(
                    dim,
                    grid_size,
                    mixer_factory,
                    use_direction_embeddings=use_direction_embeddings,
                    fusion_mode=fusion_mode,
                    use_local_mixer=use_local_mixer,
                    route_mode=route_mode,
                    share_mixer_across_routes=share_mixer_across_routes,
                    mlp_ratio=2.0,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x).flatten(2).transpose(1, 2) + self.stage1_pos
        for block in self.stage1:
            x = block(x)
        batch = x.shape[0]
        x = x.transpose(1, 2).reshape(batch, -1, self.stage1_grid, self.stage1_grid)
        x = self.downsample(x).flatten(2).transpose(1, 2) + self.stage2_pos
        for block in self.stage2:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def _directional_blocks(self) -> list[nn.Module]:
        return list(self.stage1) + list(self.stage2)

    def reset_direction_statistics(self) -> None:
        for block in self._directional_blocks():
            block.reset_direction_statistics()

    def direction_statistics(self) -> dict[str, object]:
        return _collect_direction_statistics(self._directional_blocks())


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _create_medmamba(num_classes: int) -> nn.Module:
    source = _project_root() / "third_party" / "MedMamba" / "MedMamba.py"
    if not source.exists():
        raise RuntimeError("MedMamba source is missing; rerun bash scripts/setup_wsl.sh")
    code = source.read_text(encoding="utf-8")
    marker = "\nmedmamba_t ="
    if marker not in code:
        raise RuntimeError("Pinned MedMamba source layout changed unexpectedly")
    module = types.ModuleType("pinned_medmamba")
    exec(compile(code.split(marker, 1)[0], str(source), "exec"), module.__dict__)
    return module.VSSM(
        depths=[2, 2, 8, 2], dims=[96, 192, 384, 768], num_classes=num_classes
    )


def _create_vmamba(num_classes: int) -> nn.Module:
    classification_root = _project_root() / "third_party" / "VMamba" / "classification"
    if not classification_root.exists():
        raise RuntimeError("VMamba source is missing; rerun bash scripts/setup_wsl.sh")
    path_text = str(classification_root)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)
    vmamba = importlib.import_module("models.vmamba")
    model = vmamba.vmamba_tiny_s1l8(channel_first=True)
    model.classifier.head = nn.Linear(model.num_features, num_classes)
    return model


def _create_mambavision(num_classes: int, pretrained: bool) -> nn.Module:
    try:
        from mambavision import create_model as create_mambavision
    except ImportError as exc:
        raise RuntimeError("mambavision is missing; rerun bash scripts/setup_wsl.sh") from exc
    return create_mambavision(
        "mamba_vision_T", pretrained=pretrained, num_classes=num_classes
    )


def create_model(
    model_name: str,
    num_classes: int,
    image_size: int,
    pretrained: bool = False,
) -> tuple[nn.Module, dict[str, object]]:
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_name!r}. Choices: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[model_name]
    if model_name == "medmamba_s":
        if pretrained:
            raise ValueError("Comparable public ImageNet weights are unavailable for MedMamba-S")
        model = _create_medmamba(num_classes)
    elif model_name == "vmamba_tiny":
        if pretrained:
            raise ValueError("VMamba weight loading is not enabled in this benchmark adapter")
        model = _create_vmamba(num_classes)
    elif model_name == "mambavision_tiny":
        model = _create_mambavision(num_classes, pretrained)
    elif model_name.startswith("srdf_mamba"):
        if pretrained:
            raise ValueError(f"No pretrained weights exist for the proposed model {model_name}")
        version = 2
        level = model_name.split("srdf_mamba2_", 1)[1]
        if level in {"a0_routes", "a1_mean", "a2_diremb", "a3_gate", "a4_local"}:
            model = SRDFSingleStageClassifier(
                version,
                level,
                num_classes,
                image_size=image_size,
            )
        elif level in {"a5_hier", "a6_compact", "a7_fast"}:
            model = SRDFHierarchicalClassifier(
                version,
                num_classes,
                image_size=image_size,
                compact_routes=level in {"a6_compact", "a7_fast"},
                stage1_depth=1 if level == "a7_fast" else 2,
                stage2_depth=6 if level == "a7_fast" else 8,
            )
        elif level in SRDF_A5_CONTROLS:
            control_options = {
                "b1_single_route": {"route_mode": "single_lr"},
                "b2_independent_mixers": {"share_mixer_across_routes": False},
                "b3_mean_fusion": {"fusion_mode": "mean"},
                "b4_no_local_mixer": {"use_local_mixer": False},
                "b5_no_direction_embeddings": {
                    "use_direction_embeddings": False
                },
                "b6_independent_mean": {
                    "share_mixer_across_routes": False,
                    "fusion_mode": "mean",
                },
            }
            model = SRDFHierarchicalClassifier(
                version,
                num_classes,
                image_size=image_size,
                compact_routes=False,
                **control_options[level],
            )
        else:
            raise ValueError(f"Unsupported SRDF level: {level}")
    elif spec.family == "mamba2":
        if pretrained:
            raise ValueError(f"No comparable image-pretrained weights exist for {model_name}")
        dim = 192 if model_name.endswith("_tiny") else 320
        model = VisionMambaClassifier(2, num_classes, image_size=image_size, dim=dim)
    else:
        import timm

        create_kwargs = {"pretrained": pretrained, "num_classes": num_classes}
        try:
            model = timm.create_model(spec.implementation, img_size=image_size, **create_kwargs)
        except TypeError as exc:
            if "unexpected keyword argument 'img_size'" not in str(exc):
                raise
            if image_size != 224:
                raise ValueError(
                    f"{model_name} has a fixed 224x224 implementation; requested {image_size}."
                ) from exc
            model = timm.create_model(spec.implementation, **create_kwargs)
    metadata = {"model_name": model_name, **asdict(spec), "pretrained": pretrained}
    return model, metadata


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable
