import torch
from torch import nn

from cervical_benchmark import models as model_module
from cervical_benchmark.models import (
    CompactMultiDirectionalMambaBlock,
    MultiDirectionalMambaBlock,
    SRDFDirectionalBlock,
    create_model,
    parameter_counts,
)


def test_four_direction_permutations_return_to_canonical_order() -> None:
    block = MultiDirectionalMambaBlock(dim=8, grid_size=2, mixer_factory=nn.Identity)
    block.direction_embeddings.data.zero_()
    block.direction_score.weight.data.zero_()
    for parameter in block.mlp.parameters():
        parameter.data.zero_()
    tokens = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    expected = tokens + block.norm1(tokens)
    actual = block(tokens)
    torch.testing.assert_close(actual, expected)


def test_compact_directional_block_preserves_shape_and_reports_gates() -> None:
    block = CompactMultiDirectionalMambaBlock(dim=16, grid_size=2, mixer_factory=nn.Identity)
    block.eval()
    output = block(torch.randn(2, 4, 16))
    statistics = block.direction_statistics()
    assert output.shape == (2, 4, 16)
    assert statistics is not None
    torch.testing.assert_close(statistics.sum(), torch.tensor(1.0))


def test_srdf_a1_mean_is_canonical_after_inverse_alignment() -> None:
    block = SRDFDirectionalBlock(
        dim=8,
        grid_size=2,
        mixer_factory=nn.Identity,
        use_direction_embeddings=False,
        fusion_mode="mean",
        use_local_mixer=False,
    )
    for parameter in block.mlp.parameters():
        parameter.data.zero_()
    tokens = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    expected = tokens + block.norm1(tokens)
    actual = block(tokens)
    torch.testing.assert_close(actual, expected)


def test_srdf_mean_and_gate_statistics_sum_to_one() -> None:
    for fusion_mode in ("mean", "gate"):
        block = SRDFDirectionalBlock(
            dim=8,
            grid_size=2,
            mixer_factory=nn.Identity,
            use_direction_embeddings=True,
            fusion_mode=fusion_mode,
            use_local_mixer=True,
        )
        block.eval()
        output = block(torch.randn(2, 4, 8))
        statistics = block.direction_statistics()
        assert output.shape == (2, 4, 8)
        assert statistics is not None
        torch.testing.assert_close(statistics.sum(), torch.tensor(1.0))


def test_b5_only_removes_a5_direction_embeddings(monkeypatch) -> None:
    monkeypatch.setattr(
        model_module,
        "_srdf_mixer_factory",
        lambda _version, _dim: nn.Identity,
    )
    full, full_metadata = create_model(
        "srdf_mamba2_a5_hier", 5, 224, pretrained=False
    )
    full_parameters, _ = parameter_counts(full)
    assert all(
        block.direction_embeddings is not None
        for block in [*full.stage1, *full.stage2]
    )
    del full

    no_embeddings, b5_metadata = create_model(
        "srdf_mamba2_b5_no_direction_embeddings", 5, 224, pretrained=False
    )
    b5_parameters, _ = parameter_counts(no_embeddings)
    assert all(
        block.direction_embeddings is None
        for block in [*no_embeddings.stage1, *no_embeddings.stage2]
    )
    assert full_parameters - b5_parameters == 13_312
    assert full_metadata["publication_name"] == "SRDF-Mamba2-Full"
    assert b5_metadata["publication_name"] == "SRDF-Full-NoRouteEmbedding"


def test_a0_to_a4_share_the_same_single_stage_code_path(monkeypatch) -> None:
    monkeypatch.setattr(
        model_module,
        "_srdf_mixer_factory",
        lambda _version, _dim: nn.Identity,
    )
    expectations = {
        "srdf_mamba2_a0_routes": (False, False, "mean", False),
        "srdf_mamba2_a1_mean": (True, False, "mean", False),
        "srdf_mamba2_a2_diremb": (True, True, "mean", False),
        "srdf_mamba2_a3_gate": (True, True, "gate", False),
        "srdf_mamba2_a4_local": (True, True, "gate", True),
    }
    for model_name, (
        has_state_mixer,
        has_embeddings,
        fusion_mode,
        has_local,
    ) in expectations.items():
        model, metadata = create_model(model_name, 5, 224, pretrained=False)
        assert isinstance(model, model_module.SRDFSingleStageClassifier)
        first_block = model.blocks[0]
        assert first_block.use_state_mixer is has_state_mixer
        assert (first_block.direction_embeddings is not None) is has_embeddings
        assert first_block.fusion_mode == fusion_mode
        assert (first_block.local_mixer is not None) is has_local
        assert metadata["publication_name"]
