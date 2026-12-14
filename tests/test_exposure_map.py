import numpy as np
import pytest

from mmi_mapper.exposure import PAGER_BINS, pager_table
from mmi_mapper.model import Event


def test_pager_table_bins_sum_population():
    mmi = np.array([1.0, 3.0, 5.2, 6.6, 7.6, 9.9])
    pop = np.array([10, 20, 30, 40, 50, 60.0])
    t = pager_table({"Medyan": mmi}, pop)
    assert list(t.MMI) == [b[0] for b in PAGER_BINS]
    assert t.Medyan.sum() == pop.sum()
    assert t.set_index("MMI").loc["VII", "Medyan"] == 40


def test_layered_map_and_exposure_small():
    pytest.importorskip("geonamescache")
    from mmi_mapper.exposure import exposure
    from mmi_mapper.grid import run_latlon_grid
    from mmi_mapper.mapping import layered_map

    ev = Event(6.0, 38.4, 39.1, 10.0)
    g, rup = run_latlon_grid(ev, 0.5, 0.1)
    assert not rup.is_finite  # Mw < 6.5 → nokta kaynak
    table, places, _ = exposure(ev, 0.7, rupture=rup)
    assert table.Medyan.sum() == pytest.approx(places.population.sum())
    html = layered_map(ev, g, rup, places=places).get_root().render()
    assert "Medyan MMI" in html and html.count("ImageOverlay") + html.count("imageOverlay") >= 6


def test_cli_noninteractive(tmp_path):
    from mmi_mapper.cli import main

    out = tmp_path / "m.html"
    main(["--mag", "6.0", "--lat", "38.4", "--lon", "39.1", "--site", "38.67,39.22", "--vs30", "400",
          "--html", str(out), "--no-browser"])
    assert out.exists()


def test_exposure_empty_offshore_does_not_crash():
    pytest.importorskip("geonamescache")
    from mmi_mapper.exposure import exposure

    table, places, rup = exposure(Event(6.0, 33.5, 28.7, 10.0), half_width_deg=0.4)
    assert table.Medyan.sum() == 0.0
    assert places.empty
    assert not rup.is_finite


def test_raster_points_with_geotiff_and_empty_window(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from mmi_mapper.exposure import raster_points

    tif = tmp_path / "pop.tif"
    data = np.array([[100.0, 0.0], [250.0, -9999.0]], dtype=np.float32)
    with rasterio.open(
        tif, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(37.0, 38.0, 0.1, 0.1), nodata=-9999.0,
    ) as dst:
        dst.write(data, 1)

    pts = raster_points(tif, (37.8, 38.0), (37.0, 37.2))
    assert len(pts) == 2
    assert pts["population"].sum() == pytest.approx(350.0)
    # Kısmi piksel penceresinde piksel merkezleri kaymamalı
    sub = raster_points(tif, (37.82, 37.98), (37.02, 37.18))
    assert len(sub) == 2
    assert np.allclose(sorted(sub["lat"]), [37.85, 37.95], atol=1e-6)
    assert np.allclose(sorted(sub["lon"]), [37.05, 37.05], atol=1e-6)
    empty = raster_points(tif, (40.0, 41.0), (40.0, 41.0))
    assert empty.empty


def test_make_figures_uses_shakemap_rupture():
    import importlib.util
    from pathlib import Path
    from mmi_mapper import scale

    path = Path(__file__).resolve().parent.parent / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.KAHRAMANMARAS_RUPTURE.name == "us6000jllz_shakemap.geojson"
    assert mod.KAHRAMANMARAS_RUPTURE.exists()
    assert mod.MMI_COLORS is scale.MMI_COLORS
    src = path.read_text(encoding="utf-8")
    assert "rupture_geojson=KAHRAMANMARAS_RUPTURE" in src
