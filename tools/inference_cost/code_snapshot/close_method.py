"""Scratch PlainMamba-L1 classifier for the follow-up benchmark."""

from torch import nn

if __package__:
    from .plainmamba_l1.custom_avg_pooling import CustomAveragePooling
    from .plainmamba_l1.plain_mamba import PlainMamba
else:
    from plainmamba_l1.custom_avg_pooling import CustomAveragePooling
    from plainmamba_l1.plain_mamba import PlainMamba


MODEL_KEY = "plainmamba_l1"
UPSTREAM_COMMIT = "0975a1d0d8bca50e7b85cf15e53de2a383ae12a0"


class PlainMambaClassifier(nn.Module):
    """The official L1 backbone, token average and linear classification head."""

    def __init__(self, num_classes: int, image_size: int):
        super().__init__()
        self.backbone = PlainMamba(arch="L1", img_size=image_size, drop_path_rate=0.2)
        self.neck = CustomAveragePooling()
        self.head = nn.Module()
        self.head.fc = nn.Linear(self.backbone.embed_dims, num_classes)

        # Replicate ImageClassifier.init_cfg, followed by child init_weights().
        # MMCV's initializer traverses all Linear modules, including dt_proj.
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.backbone.init_weights()
        # LinearClsHead has its own Normal(std=0.01) initialization.
        nn.init.normal_(self.head.fc.weight, std=0.01)
        nn.init.zeros_(self.head.fc.bias)

    def forward(self, images):
        return self.head.fc(self.neck(self.backbone(images)))


def create_close_model(model_name: str, num_classes: int, image_size: int = 224,
                       pretrained: bool = False) -> nn.Module:
    if model_name != MODEL_KEY:
        raise ValueError(f"Unknown close architecture {model_name!r}")
    if pretrained:
        raise ValueError("PlainMamba-L1 is assigned to the scratch panel")
    if not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"Invalid number of classes {num_classes!r}")
    if not isinstance(image_size, int) or image_size < 16 or image_size % 16:
        raise ValueError(f"Expected a positive multiple of the patch size 16, got {image_size!r}")
    return PlainMambaClassifier(num_classes, image_size)
