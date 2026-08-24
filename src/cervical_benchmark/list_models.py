from __future__ import annotations

import argparse

from .models import MODEL_REGISTRY, create_model, parameter_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="List or instantiate benchmark models")
    parser.add_argument("--validate", action="store_true", help="Instantiate every model on CPU")
    parser.add_argument("--models", nargs="*", help="Restrict listing/validation to model names")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    for name, spec in MODEL_REGISTRY.items():
        if args.models and name not in args.models:
            continue
        suffix = ""
        if args.validate:
            try:
                model, _ = create_model(name, 5, args.image_size, pretrained=False)
                total, _ = parameter_counts(model)
                suffix = f"  {total / 1e6:.2f}M parameters"
                del model
            except Exception as exc:
                suffix = f"  ERROR: {exc}"
        print(f"{name:34s} {spec.family:12s} {spec.implementation}{suffix}")


if __name__ == "__main__":
    main()
