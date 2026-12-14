import numpy as np
import pytest

from mmi_mapper import ipe
from mmi_mapper.coords import dms_to_decimal, haversine_km


def test_dms():
    assert dms_to_decimal("39°55'29.1\"N") == pytest.approx(39.92475, abs=1e-5)
    assert dms_to_decimal("32°50'12.6\"W") < 0


def test_haversine_one_degree_lat():
    assert haversine_km(37, 37, 38, 37) == pytest.approx(111.2, abs=0.2)


def test_legacy_overpredicts_vs_allen_at_100_300_km():
    # Literatür taramasındaki iddia: eski formül 100–300 km'de ~1,5–2 MMI fazla tahmin eder
    for mw in (6.0, 7.0, 7.8):
        r = np.array([100.0, 200.0, 300.0])
        old, _ = ipe.legacy_unverified(mw, r, 10.0)
        allen, _ = ipe.allen2012_rhyp(mw, np.hypot(r, 10.0))
        diff = old - allen
        assert np.all(diff > 1.4) and np.all(diff < 2.3)


def test_bayrak_monotonic_and_sigma():
    r = np.array([5, 20, 50, 100, 200.0])
    for m in ipe.BAYRAK2019:
        mean, sd = ipe.bayrak2019(7.0, r, 10.0, m)
        assert np.all(np.diff(mean) < 0)
        assert np.allclose(sd, ipe.BAYRAK2019[m]["sigma"])


def test_allen_sigma_limits():
    _, sd = ipe.allen2012_rrup(7.0, np.array([0.0, 1e4]))
    assert sd[0] == pytest.approx(0.95)
    assert sd[1] == pytest.approx(0.72, abs=1e-3)


def test_bayrak2019_depth_out_of_range_warns_and_returns_nan():
    with pytest.warns(UserWarning, match="derinlik"):
        mean, sd = ipe.bayrak2019(4.54, np.array([50.0, 150.0]), 252.0, "R3")
    assert mean.shape == (2,) and sd.shape == (2,)
    assert np.all(np.isnan(mean)) and np.all(np.isnan(sd))

    with pytest.warns(UserWarning, match="derinlik"):
        m_shallow, s_shallow = ipe.bayrak2019(5.5, 30.0, 2.0, "R3")
    assert np.isnan(m_shallow) and np.isnan(s_shallow)

    # Geçerlilik sınırlarında (3 ve 80 km) sonlu değer dönmeli
    for h in (3.0, 80.0):
        m_ok, s_ok = ipe.bayrak2019(5.5, np.array([30.0]), h, "R3")
        assert np.all(np.isfinite(m_ok)) and np.all(np.isfinite(s_ok))


def test_allen2012_rhyp_clipped_to_physical_bounds():
    low, _ = ipe.allen2012_rhyp(4.5, np.array([400.0, 1000.0]))
    high_sat, _ = ipe.allen2012_rhyp(9.5, np.array([0.5, 1.0]))
    # Rm = m1 + m2*exp(M-5) ≈ 0 civarında (M≈2.72, r→0) kırpılmadan >10 üretir; 10.0'a kırpılmalı
    high_clip, _ = ipe.allen2012_rhyp(2.72, np.array([1e-3]))
    assert np.all(low >= 1.0) and low[-1] == pytest.approx(1.0)
    assert np.all((high_sat >= 1.0) & (high_sat <= 10.0))
    assert high_clip[0] == pytest.approx(10.0)


def test_ipe_docstring_references_test_physics():
    assert "tests/test_physics.py" in (ipe.__doc__ or "")
    assert "tests/test_ipe.py" not in (ipe.__doc__ or "")
