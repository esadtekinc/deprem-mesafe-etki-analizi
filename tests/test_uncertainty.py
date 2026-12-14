import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mmi_mapper.uncertainty import LogicTree, add_uncertainty, exceedance, mixture_quantile


def test_single_normal_quantiles_and_exceedance():
    mu, sd = np.array([7.0]), np.array([0.8])
    assert mixture_quantile(0.84, [mu], [sd], [1.0])[0] == pytest.approx(7 + norm.ppf(0.84) * 0.8, abs=1e-3)
    assert exceedance(mu, sd, 7.0)[0] == pytest.approx(0.5)
    # literatür taramasındaki tanım: P(MMI ≥ VIII) = 1 − Φ((8 − μ)/σ)
    assert exceedance(mu, sd, 8.0)[0] == pytest.approx(1 - norm.cdf((8 - 7) / 0.8))


def test_mixture_properties():
    df = pd.DataFrame({
        "allen2012_rrup": [6.0, 8.0], "allen2012_rrup_sd": [0.8, 0.9],
        "kale2015_wgrw12": [6.5, 7.5], "kale2015_wgrw12_sd": [1.0, 1.0],
        "kale2015_ba14": [5.5, 7.0], "kale2015_ba14_sd": [1.0, 1.0],
        "bayrak2019": [6.2, 7.8], "bayrak2019_sd": [1.27, 1.27],
    })
    out = add_uncertainty(df, LogicTree(), finite=False)
    assert np.all(out.lt_p16 < out.lt_p50) and np.all(out.lt_p50 < out.lt_p84)
    assert np.all((out.p_ge_8 <= out.p_ge_7) & (out.p_ge_7 <= 1) & (out.p_ge_8 >= 0))
    assert sum(out.attrs["logic_tree_weights"].values()) == pytest.approx(1.0)
    assert len(out.attrs["logic_tree_weights"]) >= 3


def test_finite_fault_downweights_bayrak():
    w = LogicTree().effective(finite=True)
    assert w["bayrak2019"] < 0.06 and sum(w.values()) == pytest.approx(1.0)


def test_zero_weights_and_missing_columns_raise():
    with pytest.raises(ValueError):
        LogicTree(weights={"allen2012_rrup": 0.0}).effective(finite=False)
    with pytest.raises(ValueError):
        add_uncertainty(pd.DataFrame({"foo": [1.0]}), LogicTree(), finite=False)


def test_add_uncertainty_empty_dataframe():
    df = pd.DataFrame({
        "allen2012_rrup": pd.Series(dtype=float), "allen2012_rrup_sd": pd.Series(dtype=float),
        "kale2015_wgrw12": pd.Series(dtype=float), "kale2015_wgrw12_sd": pd.Series(dtype=float),
        "kale2015_ba14": pd.Series(dtype=float), "kale2015_ba14_sd": pd.Series(dtype=float),
        "bayrak2019": pd.Series(dtype=float), "bayrak2019_sd": pd.Series(dtype=float),
    })
    out = add_uncertainty(df, LogicTree(), finite=False)
    assert len(out) == 0
    assert {"lt_mean", "lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"} <= set(out.columns)


def test_logic_tree_uses_rhyp_for_point_and_rrup_for_finite():
    w_pt = LogicTree().effective(finite=False)
    assert "allen2012_rhyp" in w_pt and "allen2012_rrup" not in w_pt
    assert w_pt["allen2012_rhyp"] == pytest.approx(0.30)
    assert sum(w_pt.values()) == pytest.approx(1.0)

    w_fin = LogicTree().effective(finite=True)
    assert "allen2012_rrup" in w_fin and "allen2012_rhyp" not in w_fin
    assert sum(w_fin.values()) == pytest.approx(1.0)


def test_add_uncertainty_renormalizes_nan_branch_and_clips_to_physical_bounds():
    df = pd.DataFrame({
        "allen2012_rhyp": [1.0, 9.8], "allen2012_rhyp_sd": [1.0, 1.0],
        "kale2015_wgrw12": [1.1, 9.9], "kale2015_wgrw12_sd": [1.0, 1.0],
        "kale2015_ba14": [1.0, 9.7], "kale2015_ba14_sd": [1.2, 1.2],
        "bayrak2019": [np.nan, np.nan], "bayrak2019_sd": [np.nan, np.nan],
    })
    out = add_uncertainty(df, LogicTree(), finite=False)
    for col in ("lt_mean", "lt_sd", "lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"):
        assert np.all(np.isfinite(out[col]))
    for col in ("lt_mean", "lt_p16", "lt_p50", "lt_p84"):
        assert np.all((out[col] >= 1.0) & (out[col] <= 10.0))
    assert out.lt_p16.iloc[0] == pytest.approx(1.0)
    assert out.lt_p84.iloc[1] == pytest.approx(10.0)
    eff_w = out.attrs["logic_tree_weights"]
    assert "bayrak2019" not in eff_w
    assert eff_w["allen2012_rhyp"] == pytest.approx(0.375)
    assert eff_w["kale2015_wgrw12"] == pytest.approx(0.375)
    assert eff_w["kale2015_ba14"] == pytest.approx(0.25)
    assert sum(eff_w.values()) == pytest.approx(1.0)

    # Satır bazında kısmi NaN: satır 0 tüm 4 dalı, satır 1 kalan 3 dalı kullanmalı
    df_part = pd.DataFrame({
        "allen2012_rhyp": [6.0, 6.0], "allen2012_rhyp_sd": [0.8, 0.8],
        "kale2015_wgrw12": [6.0, 6.0], "kale2015_wgrw12_sd": [0.8, 0.8],
        "kale2015_ba14": [6.0, 6.0], "kale2015_ba14_sd": [0.8, 0.8],
        "bayrak2019": [8.0, np.nan], "bayrak2019_sd": [1.0, np.nan],
    })
    out_part = add_uncertainty(df_part, LogicTree(), finite=False)
    assert out_part["lt_mean"].iloc[0] == pytest.approx(0.8 * 6.0 + 0.2 * 8.0)
    assert out_part["lt_mean"].iloc[1] == pytest.approx(6.0)


def test_exceedance_thresholds_match_pager_and_scale_boundaries():
    # MMI VII = [6.5, 7.5) → p_ge_7 eşiği 6.5; MMI VIII = [7.5, 8.5) → p_ge_8 eşiği 7.5
    df = pd.DataFrame({
        "allen2012_rhyp": [6.5, 7.5, 6.72],
        "allen2012_rhyp_sd": [1.0, 1.0, 0.8],
    })
    tree = LogicTree(weights={"allen2012_rrup": 1.0})
    out = add_uncertainty(df, tree, finite=False)
    assert out["p_ge_7"].iloc[0] == pytest.approx(0.5, abs=1e-12)
    assert out["p_ge_8"].iloc[0] == pytest.approx(norm.sf(1.0), abs=1e-12)
    assert out["p_ge_8"].iloc[1] == pytest.approx(0.5, abs=1e-12)
    assert out["p_ge_7"].iloc[1] == pytest.approx(norm.sf(-1.0), abs=1e-12)
    # Gaziantep benzeri MMI VII medyanı (6.72) için P(MMI ≥ VII) > 0.50 olmalı
    assert out["p_ge_7"].iloc[2] > 0.5


def test_deep_252km_event_drops_bayrak_and_gives_near_zero_p_ge_7():
    from mmi_mapper.model import Event, run_scenario

    ev = Event(mag=4.54, lat=36.0, lon=29.0, depth=252.0, event_id="deep_test")
    with pytest.warns(UserWarning, match="derinlik"):
        df, rup = run_scenario(ev, [36.5, 37.0], [29.5, 30.0], vs30=450.0)
    assert not rup.is_finite
    assert np.all(np.isnan(df["bayrak2019"]))
    out = add_uncertainty(df, finite=rup.is_finite)
    assert "bayrak2019" not in out.attrs["logic_tree_weights"]
    assert "allen2012_rhyp" in out.attrs["logic_tree_weights"]
    assert np.all(np.isfinite(out["lt_mean"])) and np.all(out["lt_p16"] >= 1.0)
    assert np.all(out["p_ge_7"] < 1e-2)
