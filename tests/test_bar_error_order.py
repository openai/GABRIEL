from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from gabriel.utils import plot_utils


@pytest.mark.parametrize(
    ("orientation", "order", "errors", "expected_values", "expected_errors"),
    [
        ("vertical", ["C", "A", "B"], [1, 2, 3], [20, 10, 30], [3, 1, 2]),
        (
            "horizontal",
            ["C", "A", "B"],
            {"lower": [1, 2, 3], "upper": [4, 5, 6]},
            [20, 10, 30],
            [[3, 1, 2], [6, 4, 5]],
        ),
        ("vertical", ["C", "A"], [1, 2, 3], [20, 10], [3, 1]),
        ("horizontal", ["C", "A"], [7, 8], [20, 10], [7, 8]),
        ("vertical", None, [1, 2, 3], [30, 20, 10], [2, 3, 1]),
    ],
    ids=["symmetric", "asymmetric", "subset", "subset-display-order", "automatic-order"],
)
def test_bar_plot_keeps_errors_with_values(
    monkeypatch, orientation, order, errors, expected_values, expected_errors
):
    class ReachedRenderer(Exception):
        pass

    def capture(_positions, values, **kwargs):
        error = kwargs["yerr"] if orientation == "vertical" else kwargs["xerr"]
        raise ReachedRenderer(values, error)

    def set_facecolor(_color):
        pass

    axes = SimpleNamespace(bar=capture, barh=capture, set_facecolor=set_facecolor)
    figure = SimpleNamespace(patch=SimpleNamespace(set_facecolor=set_facecolor))
    monkeypatch.setattr(plot_utils.plt, "subplots", lambda **kwargs: (figure, axes))

    with pytest.raises(ReachedRenderer) as captured:
        plot_utils.bar_plot(
            ["A", "B", "C"],
            [10, 30, 20],
            orientation=orientation,
            category_order=order,
            error_bars=errors,
        )

    values, error = captured.value.args
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_array_equal(error, expected_errors)
