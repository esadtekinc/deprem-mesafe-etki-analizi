"""Güvenlik (XSS, indirme doğrulama), CLI hata kodları ve OpenQuake'siz geri dönüş testleri."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmi_mapper import cli, mapping
from mmi_mapper.grid import run_latlon_grid
from mmi_mapper.model import Event, run_scenario
from mmi_mapper.rupture import Rupture
from mmi_mapper.uncertainty import add_uncertainty


def _load_download_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_folium_maps_escape_xss_and_suppress_nan():
    ev = Event(6.2, 38.4, 39.1, 10.0, event_id="<script>alert(1)</script>")
    rup = Rupture(
        mag=6.2, lat=38.4, lon=39.1, depth=10.0,
        quads=[np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 0.0, 11.0], [0.0, 0.0, 11.0]])],
        source="<img src=x onerror=alert(2)>", length=10.0, width=10.0,
    )
    df, _ = run_scenario(ev, [38.5], [39.2], vs30=400.0, rupture=rup)
    df = add_uncertainty(df, finite=True)
    html_s = mapping.scenario_map(ev, df, rup=rup).get_root().render()
    assert "<img src=x" not in html_s and "&lt;img src=x" in html_s

    g, _ = run_latlon_grid(ev, half_width_deg=0.4, step_deg=0.2, vs30=400.0, rupture=rup)
    obs = pd.DataFrame({
        "lat": [38.45], "lon": [39.15], "obs_mmi": [6.1],
        "source": ["<script>alert(3)</script>"], "station": [np.nan],
    })
    places = pd.DataFrame({
        "name": ["<script>alert(4)</script>"], "lat": [38.42], "lon": [39.12],
        "population": [50000], "lt_p16": [5.0], "lt_p50": [6.0], "lt_p84": [7.0], "p_ge_8": [0.1],
    })
    html_l = mapping.layered_map(ev, g, rup=rup, observations=obs, places=places).get_root().render()
    assert "<script>alert" not in html_l
    assert "<img src=x" not in html_l
    assert "nan:" not in html_l.lower()


def test_download_data_rejects_traversal_and_unsafe_urls():
    dl = _load_download_module()
    assert dl.validate_event_id("us6000jllz") == "us6000jllz"
    for bad_id in ("../etc/passwd", "us6000jllz/../../x", "a", "bad id!"):
        with pytest.raises(ValueError):
            dl.validate_event_id(bad_id)

    assert dl.validate_https_url("https://earthquake.usgs.gov/fdsnws/event/1/query").startswith("https://")
    for bad_url in (
        "file:///etc/passwd",
        "http://earthquake.usgs.gov/fdsnws/event/1/query",
        "https://evil.example.com/global_vs30.grd",
        "https://usgs.gov.evil.com/global_vs30.grd",
    ):
        with pytest.raises(ValueError):
            dl.validate_https_url(bad_url)


@pytest.mark.parametrize("argv", [
    ["--mag", "6.0"],
    ["--mag", "6.0", "--lat", "38.4", "--lon", "39.1", "--site", "38.67"],
    ["--mag", "6.0", "--lat", "95.0", "--lon", "39.1", "--site", "38.67,39.22"],
    ["--mag", "6.0", "--lat", "38.4", "--lon", "39.1", "--site", "38.67,39.22", "--vs30", "-10"],
    ["--mag", "6.0", "--lat", "38.4", "--lon", "39.1", "--site", "38.67,39.22", "--vs30", "nan"],
    ["--mag", "6.0", "--lat", "38.4", "--lon", "39.1", "--site", "38.67,39.22", "--rake", "inf"],
    ["--site", "38.67,39.22"],
])
def test_cli_validation_errors_exit_nonzero(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


def test_cli_include_ml_outputs_hybrid_line(capsys):
    cli.main(["--event", "us6000jllz", "--site", "37.5753,36.9228", "--include-ml", "--html", "", "--no-browser"])
    out = capsys.readouterr().out
    assert "Hibrit ML" in out


def test_openquake_absent_graceful_fallback(monkeypatch):
    monkeypatch.setattr("mmi_mapper.gmpe.has_openquake", lambda: False)
    ev = Event(7.0, 38.4, 39.1, 10.0)
    with pytest.warns(RuntimeWarning, match="openquake"):
        df, rup = run_scenario(ev, [38.6], [39.3], vs30=400.0)
    out = add_uncertainty(df, finite=rup.is_finite)
    assert "allen2012_rrup" in out and "bayrak2019" in out
    assert "kale2015_wgrw12" not in out
    assert np.isfinite(out["lt_p50"].iloc[0])
