"""site, scale, coords ve grid modülleri için birim ve sınır-durum testleri."""

import warnings

import numpy as np
import pytest
import rasterio

from mmi_mapper import coords, grid, scale, site
from mmi_mapper.model import Event


def test_sample_vs30_raster_matches_rasterio_sample_and_empty():
    rng = np.random.default_rng(123)
    lats = rng.uniform(31.5, 45.0, 400)
    lons = rng.uniform(22.5, 47.5, 400)

    fast = site.sample_vs30_raster(lats, lons, site.DEFAULT_RASTER)
    with rasterio.open(site.DEFAULT_RASTER) as src:
        ref = np.array([v[0] for v in src.sample(zip(lons, lats))], dtype=float)
        if src.nodata is not None:
            ref[ref == src.nodata] = np.nan
    ref[(ref <= 0) | ~np.isfinite(ref)] = np.nan

    assert np.array_equal(np.isnan(fast), np.isnan(ref))
    assert np.nanmax(np.abs(fast - ref)) == 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nan_out = site.sample_vs30_raster([np.nan, np.inf], [37.0, 37.0], site.DEFAULT_RASTER)
    assert np.all(np.isnan(nan_out))
    assert site.sample_vs30_raster([], [], site.DEFAULT_RASTER).size == 0


def test_assign_vs30_and_nehrp_class(tmp_path):
    v_given, src_given = site.assign_vs30([37.0, 38.0], [37.0, 38.0], given=420.0)
    assert np.allclose(v_given, [420.0, 420.0]) and src_given == "kullanıcı"

    v_empty, _ = site.assign_vs30([], [])
    assert v_empty.size == 0

    with pytest.warns(UserWarning):
        v_fb, src_fb = site.assign_vs30([37.0], [37.0], raster=tmp_path / "missing.tif", fallback=650.0)
    assert v_fb[0] == 650.0 and "650" in src_fb

    assert list(site.nehrp_class([1800, 800, 400, 200, 100])) == ["A", "B", "C", "D", "E"]
    assert site.nehrp_class(np.nan) is None
    assert site.nehrp_class(0.0) is None
    assert site.nehrp_class(-50.0) is None
    assert site.nehrp_class(np.inf) is None
    assert site.nehrp_class(180.0) == "E"
    assert site.nehrp_class(760.0) == "C"
    assert list(site.nehrp_class([1800, np.nan, 0.0, -10.0, 180.0])) == ["A", None, None, None, "E"]


def test_assign_vs30_out_of_raster_warns_and_labels():
    # Türkiye rasteri içinde geçerli piksel (uyarı yok)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        v_in, src_in = site.assign_vs30([37.5], [37.0])
    assert src_in == "USGS Vs30 rasteri" and np.isfinite(v_in[0])
    assert not any(issubclass(w.category, (UserWarning, PendingDeprecationWarning, DeprecationWarning)) for w in rec)

    # Tümü Türkiye rasteri dışında (Kahire civarı)
    with pytest.warns(UserWarning, match="fallback"):
        v_out, src_out = site.assign_vs30([30.0], [31.2])
    assert v_out[0] == pytest.approx(760.0)
    assert src_out == "Varsayılan 760 m/s (raster dışı)"

    # Kısmi raster dışı
    with pytest.warns(UserWarning, match="fallback"):
        v_mix, src_mix = site.assign_vs30([37.5, 30.0], [37.0, 31.2])
    assert v_mix[0] == pytest.approx(v_in[0]) and v_mix[1] == pytest.approx(760.0)
    assert src_mix == "USGS Vs30 rasteri (kısmi 760 m/s fallback)"


def test_scale_and_mapping_color_single_source_of_truth():
    from matplotlib.colors import ListedColormap, to_hex
    from mmi_mapper import mapping

    assert len(scale.MMI_COLORS) == 10
    assert mapping.MMI_COLORS is scale.MMI_COLORS

    cmap = ListedColormap(mapping.MMI_COLORS)
    for k in range(1, 11):
        _, desc_col = scale.describe(float(k))
        assert desc_col == scale.MMI_COLORS[k - 1]
        rgba = cmap((np.clip(float(k), 0.5, 10.5) - 0.5) / (10.5 - 0.5))
        assert to_hex(rgba).lower() == desc_col.lower()

    # Eski 1-sınıf kaymasının giderildiğini örnek sınıflarda doğrula
    assert scale.describe(3.0)[1] == "#a0e6ff"
    assert scale.describe(4.4) == ("Hafif", "#80ffff")
    assert scale.describe(7.0) == ("Çok güçlü", "#ffc800")
    assert scale.describe(8.0) == ("Şiddetli", "#ff9100")
    assert scale.describe(9.2) == ("Yıkıcı", "#ff0000")
    assert scale.describe(10.0) == ("Aşırı", "#c80000")


def test_scale_edge_cases():
    for bad in (None, np.nan, np.float32(np.nan), np.inf, -np.inf, True):
        assert scale.to_roman(bad) == "-"
        assert scale.describe(bad) == ("Belirsiz", "#cccccc")
    assert scale.to_roman(0.2) == "I"
    assert scale.to_roman(13.0) == "XII"
    assert scale.describe(7.6)[0] == "Şiddetli"


def test_coords_validation_and_antipodal():
    for bad_dms in ("39°60'10\"N", "39°10'60.0\"N", "91°00'00\"N", "181°00'00\"E"):
        with pytest.raises(ValueError):
            coords.dms_to_decimal(bad_dms)
    for bad_coord in (None, "", "   ", "nan", "inf", True):
        with pytest.raises(ValueError):
            coords.parse_coordinate(bad_coord)
    for bad_pair in ((-91.0, 30.0), (91.0, 30.0), (37.0, 181.0), (True, 30.0), (np.nan, 30.0)):
        with pytest.raises(ValueError):
            coords.validate_latlon(*bad_pair)
    assert coords.validate_latlon(37.5, 36.9) == (37.5, 36.9)
    d_anti = coords.haversine_km(0.0, 0.0, 0.0, 180.0)
    assert np.isfinite(d_anti) and d_anti == pytest.approx(np.pi * coords.EARTH_RADIUS_KM, rel=1e-6)


def test_grid_make_and_run():
    ev = Event(5.8, 38.4, 39.1, 10.0)
    lat, lon, shape = grid.make_grid(ev, half_width_km=50.0, spacing_km=25.0)
    assert shape == (5, 5) and lat.size == 25 and lon.size == 25
    df, rup = grid.run_grid(ev, half_width_km=20.0, spacing_km=20.0, vs30=400.0)
    assert not rup.is_finite
    assert df.attrs["grid_shape"] == (3, 3)
    assert {"lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"} <= set(df.columns)
