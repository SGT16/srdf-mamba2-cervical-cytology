import matplotlib

from cervical_benchmark import reporting  # noqa: F401


def test_plotting_uses_noninteractive_backend() -> None:
    assert matplotlib.get_backend().lower() == "agg"
