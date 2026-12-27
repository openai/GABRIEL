"""Regression output should describe a single fit."""

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from gabriel.utils.plot_utils import regression_plot


@pytest.fixture
def data():
    # The last observation makes the two standard error estimates differ.
    return pd.DataFrame({"x": [*range(11), 20], "y": [1, 2] * 5 + [1, 12]})


def fit(data, **kwargs):
    results = regression_plot(
        data, x="x", y="y", bins=3, show_plots=False, latex_options=False, **kwargs
    )
    return results[("y", "x")]


@pytest.mark.parametrize("robust,cov_type", [(True, "HC3"), (False, "nonrobust")])
def test_summary_matches_coefficient_table(data, robust, cov_type, capsys):
    result = fit(data, robust=robust)["simple"]
    fitted = result["sm_results"]

    assert fitted.cov_type == cov_type
    assert fitted.use_t
    assert fitted.bse["x"] == pytest.approx(result["se"]["x"])
    assert fitted.pvalues["x"] == pytest.approx(result["p"]["x"])
    # With a single slope, the overall F and two-sided t tests coincide.
    assert result["F"] == pytest.approx(result["t"]["x"] ** 2)
    assert fitted.f_pvalue == pytest.approx(result["p"]["x"])
    assert f"se({cov_type})" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["constant", "redundant_control", "duplicate_label"])
def test_unavailable_robust_joint_test(data, case):
    if case == "constant":
        result = fit(data.assign(x=3))["simple"]
    elif case == "redundant_control":
        result = fit(data.assign(z=1), controls="z")["with_controls"]
    else:
        result = fit(data, rename_map={"x": "Intercept"})["simple"]

    assert pd.isna(result["F"])
    assert pd.isna(result["sm_results"].fvalue)
    assert pd.isna(result["sm_results"].f_pvalue)


def test_zero_covariance_has_no_robust_joint_test(data):
    # R-squared is undefined for a constant outcome.
    with np.errstate(invalid="ignore"):
        result = fit(data.assign(y=0), print_summary=False)["simple"]
    assert (result["se"] == 0).all()
    assert pd.isna(result["F"])
    assert pd.isna(result["sm_results"].f_pvalue)
