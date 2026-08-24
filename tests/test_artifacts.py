from pathlib import Path

import pandas as pd
from PIL import Image

from cervical_benchmark.artifacts import save_annotated_predictions


def test_annotated_predictions_only_save_selected_examples(tmp_path: Path) -> None:
    image_path = tmp_path / "source.jpg"
    Image.new("RGB", (32, 32), "white").save(image_path)
    rows = []
    for index in range(10):
        correct = index < 5
        rows.append(
            {
                "path": str(image_path),
                "true_label": "A",
                "predicted_label": "A" if correct else "B",
                "confidence": 0.99 - index / 100,
                "correct": correct,
            }
        )

    output = tmp_path / "annotated"
    save_annotated_predictions(pd.DataFrame(rows), output, examples_per_group=2)

    assert len(list((output / "correct").glob("*.jpg"))) == 2
    assert len(list((output / "incorrect").glob("*.jpg"))) == 2
    assert (output / "paper_examples_correct.jpg").exists()
    assert (output / "paper_examples_incorrect.jpg").exists()
