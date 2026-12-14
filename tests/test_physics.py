"""Aşama 1 testleri: OpenQuake ile birebir eşleşme ve geometri doğrulaması."""

from pathlib import Path

import numpy as np
import pytest

from mmi_mapper import gmice, gmpe, ipe, rupture
from mmi_mapper.model import Event, run_scenario

_REQ_OQ = pytest.mark.skipif(not gmpe.has_openquake(), reason="openquake.hazardlib kurulu değil")
R = np.array([1.0, 5, 20, 49, 51, 100, 250, 400])


@_REQ_OQ
@pytest.mark.parametrize("mag", [5.0, 6.3, 7.8])
def test_allen2012_matches_openquake(mag):
    from openquake.hazardlib.contexts import RuptureContext, get_mean_stds
    from openquake.hazardlib.gsim.allen_2012_ipe import AllenEtAl2012, AllenEtAl2012Rhypo
    from openquake.hazardlib.imt import MMI

    ctx = RuptureContext()
    ctx.mag = mag
    ctx.rrup = R
    ctx.rhypo = R
    ctx.sids = np.arange(len(R))
    for ours, cls in ((ipe.allen2012_rrup, AllenEtAl2012), (ipe.allen2012_rhyp, AllenEtAl2012Rhypo)):
        mean, sd = ours(mag, R)
        oq_mean, oq_sd, _, _ = get_mean_stds(cls(), ctx, [MMI()])
        expected_mean = np.clip(oq_mean[0], 1.0, 10.0) if ours is ipe.allen2012_rhyp else oq_mean[0]
        np.testing.assert_allclose(mean, expected_mean, atol=1e-10)
        np.testing.assert_allclose(sd, oq_sd[0], atol=1e-10)


def test_wgrw12_continuity_and_known_values():
    # Parçalı doğrunun kırılma noktalarında süreklilik (ShakeMap uygulaması ile aynı katsayılar)
    for lp in (-1.21, 0.53):
        lo, _, _ = gmice.wgrw12_pgv(10 ** (lp - 1e-9))
        hi, _, _ = gmice.wgrw12_pgv(10 ** (lp + 1e-9))
        assert abs(lo - hi) < 0.02
    mmi, _, sd = gmice.wgrw12_pgv(np.array([10.0]))
    assert mmi[0] == pytest.approx(2.89 + 3.16 * 1.0)
    assert sd[0] == 0.63


def test_bilal_askan_abstract_equation():
    mmi, slope, _ = gmice.bilal_askan2014_pgv(np.array([30.0]))
    assert mmi[0] == pytest.approx(2.673 + 4.340 * np.log10(30.0))
    assert slope[0] == pytest.approx(4.340 * np.log10(np.e))


@_REQ_OQ
def test_finite_fault_distances_match_openquake_planar_surface():
    from openquake.hazardlib.geo import Mesh, Point
    from openquake.hazardlib.geo.surface import PlanarSurface

    r = rupture.rupture_from_trace(7.0, 37.0, 37.0, 10.0, [(36.8, 36.9), (37.2, 37.1)], dip=45, ztor=2, width=20)
    q = r.quads[0]
    lo, la = r.proj.lonlat(q[:, 0], q[:, 1])
    surf = PlanarSurface.from_corner_points(*[Point(lo[i], la[i], q[i, 2]) for i in range(4)])
    rng = np.random.default_rng(0)
    lat, lon = 36.5 + rng.random(150), 36.5 + rng.random(150)
    mesh = Mesh(lon, lat, np.zeros_like(lon))
    d = r.distances(lat, lon)
    np.testing.assert_allclose(d["rrup"], surf.get_min_distance(mesh), atol=0.3)
    np.testing.assert_allclose(d["rjb"], surf.get_joyner_boore_distance(mesh), atol=0.3)


def test_vertical_fault_rrup_shapely():
    r = rupture.rupture_from_trace(7.0, 37.0, 37.0, 10.0, [(36.8, 37.0), (37.2, 37.0)], dip=90, ztor=0, width=15)
    d = r.distances([37.0, 37.2], [37.0, 37.0])
    assert d["rjb"][0] < 0.05 and d["rrup"][0] < 0.05
    assert d["rjb"][1] == pytest.approx(d["rrup"][1], abs=0.05)


def test_thingbaijam_strike_slip_length():
    L, W = rupture.thingbaijam2017(7.8, 0.0)
    assert L == pytest.approx(10 ** (-2.943 + 0.681 * 7.8))
    assert W == pytest.approx(10 ** (-0.543 + 0.261 * 7.8))


@_REQ_OQ
@pytest.mark.parametrize("mag", [5.5, 6.5, 7.8])
def test_thingbaijam_matches_openquake(mag):
    from openquake.hazardlib.scalerel import thingbaijam2017 as oq_t

    cases = [
        (0.0, oq_t.ThingbaijamStrikeSlip()),
        (90.0, oq_t.ThingbaijamReverseFault()),
        (270.0, oq_t.ThingbaijamNormalFault()),
    ]
    for rk, cls in cases:
        L, W = rupture.thingbaijam2017(mag, rk)
        assert L == pytest.approx(cls.get_median_length(mag), abs=1e-12)
        assert W == pytest.approx(cls.get_median_width(mag), abs=1e-12)


@_REQ_OQ
def test_kale2015_rake_normalization():
    mu_270, sd_270, tau_270, phi_270 = gmpe.kale2015_pgv(7.0, 270.0, np.array([20.0]), np.array([400.0]))
    mu_m90, sd_m90, tau_m90, phi_m90 = gmpe.kale2015_pgv(7.0, -90.0, np.array([20.0]), np.array([400.0]))
    mu_ss, _, _, _ = gmpe.kale2015_pgv(7.0, 0.0, np.array([20.0]), np.array([400.0]))
    np.testing.assert_allclose(mu_270, mu_m90, atol=1e-12)
    np.testing.assert_allclose(sd_270, sd_m90, atol=1e-12)
    np.testing.assert_allclose(tau_270, tau_m90, atol=1e-12)
    np.testing.assert_allclose(phi_270, phi_m90, atol=1e-12)
    np.testing.assert_allclose(np.hypot(tau_270, phi_270), sd_270, atol=1e-6)
    assert abs(mu_270[0] - mu_ss[0]) > 0.1


def test_ffm_multigrid_width_rake_and_trace():
    ffm = Path(__file__).resolve().parent.parent / "data" / "ruptures" / "us7000c7y0_ffm.geojson"
    rup = rupture.rupture_from_geojson(7.0, 37.8973, 26.7838, 21.0, ffm)
    assert rup.width == pytest.approx(25.0, abs=0.5)
    assert -100.0 < rup.rake < -80.0
    assert len(rup.trace_lonlat()) == 16
    assert rup.distances([], [])["rrup"].size == 0
    with pytest.raises(ValueError):
        rupture.rupture_from_trace(7.0, 37.0, 37.0, 10.0, [(36.8, 37.0), (37.2, 37.0)], dip=0.0)


def test_kahramanmaras_gem_rupture_is_finite_and_closer():
    ev = Event(mag=7.8, lat=37.226, lon=37.014, depth=10.0)
    df, rup = run_scenario(ev, [36.2023], [36.1613], vs30=400)  # Antakya
    assert rup.is_finite and rup.length > 200
    assert df.rjb.iloc[0] < df.repi.iloc[0] / 3
    # sonlu fayla Allen Rrup, nokta kaynak Rhyp'ten belirgin yüksek olmalı
    assert df.allen2012_rrup.iloc[0] > df.allen2012_rhyp.iloc[0] + 1.0


def test_pazarcik_shakemap_includes_narli_branch_and_distances():
    sm = Path(__file__).resolve().parent.parent / "data" / "ruptures" / "us6000jllz_shakemap.geojson"
    rup = rupture.rupture_from_geojson(7.8, 37.2256, 37.0143, 10.0, sm)
    assert len(rup.quads) == 17  # 15 DAF + 2 Narlı başlangıç kolu
    d_epi = rup.distances([37.2256], [37.0143])
    assert d_epi["rjb"][0] == pytest.approx(3.81, abs=0.05)
    # KOERI KHMN / ShakeMap NAR istasyonu (Narlı kolu üzerinde)
    d_nar = rup.distances([37.392], [37.157])
    assert d_nar["rjb"][0] < 1.0
    assert d_nar["rjb"][0] == pytest.approx(0.095, abs=0.02)
    # AFAD 4615 istasyonu
    d_4615 = rup.distances([37.387], [37.138])
    assert d_4615["rjb"][0] < 2.0


def test_geojson_flat_hole_ignored_and_metadata_rake_and_deep_km(tmp_path):
    import json

    # 1) Düz iç delik (sabit z) yok sayılmalı; gerçek 3B kol okunmalı
    ext_3d = [[37.0, 37.0, 1.0], [37.2, 37.0, 1.0], [37.2, 37.0, 16.0], [37.0, 37.0, 16.0], [37.0, 37.0, 1.0]]
    flat_hole = [[37.05, 37.01, 1.0], [37.15, 37.01, 1.0], [37.15, 37.05, 1.0], [37.05, 37.05, 1.0], [37.05, 37.01, 1.0]]
    branch_3d = [[37.1, 37.1, 1.0], [37.15, 37.2, 1.0], [37.15, 37.2, 16.0], [37.1, 37.1, 16.0], [37.1, 37.1, 1.0]]

    f_hole = tmp_path / "with_hole.geojson"
    f_hole.write_text(json.dumps({
        "type": "FeatureCollection",
        "metadata": {"rake": -90.0},
        "features": [{
            "type": "Feature",
            "properties": {"rupture type": "rupture extent"},
            "geometry": {"type": "MultiPolygon", "coordinates": [[ext_3d, flat_hole, branch_3d]]},
        }],
    }), encoding="utf-8")
    rup = rupture.rupture_from_geojson(7.0, 37.0, 37.1, 10.0, f_hole)
    assert len(rup.quads) == 2  # ext_3d + branch_3d; flat_hole dışlandı
    assert rup.rake == pytest.approx(-90.0)

    # 2) metadata.rake yoksa 0.0 dönmeli
    f_norake = tmp_path / "no_rake.geojson"
    f_norake.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ext_3d]},
        }],
    }), encoding="utf-8")
    assert rupture.rupture_from_geojson(7.0, 37.0, 37.1, 10.0, f_norake).rake == pytest.approx(0.0)

    # 3) 100–300 km derinlikli km verisi yanlışlıkla 1000'e bölünmemeli
    deep_km_ring = [[37.0, 37.0, 120.0], [37.2, 37.0, 120.0], [37.2, 37.1, 260.0], [37.0, 37.1, 260.0], [37.0, 37.0, 120.0]]
    f_deep = tmp_path / "deep_km.geojson"
    f_deep.write_text(json.dumps({
        "type": "FeatureCollection",
        "metadata": {"depth": 180.0},
        "features": [{
            "type": "Feature",
            "properties": {"rupture type": "rupture extent"},
            "geometry": {"type": "Polygon", "coordinates": [deep_km_ring]},
        }],
    }), encoding="utf-8")
    rup_deep = rupture.rupture_from_geojson(7.0, 37.0, 37.1, 180.0, f_deep)
    assert rup_deep.ztor == pytest.approx(120.0)
    assert max(q[:, 2].max() for q in rup_deep.quads) == pytest.approx(260.0)

    # 4) Açık metre birimi metadata'sı varsa 100–700 aralığında da metre dönüşümü çalışmalı
    meter_ring = [[37.0, 37.0, 100.0], [37.2, 37.0, 100.0], [37.2, 37.0, 500.0], [37.0, 37.0, 500.0], [37.0, 37.0, 100.0]]
    f_m = tmp_path / "explicit_m.geojson"
    f_m.write_text(json.dumps({
        "type": "FeatureCollection",
        "metadata": {"depth_units": "meters"},
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [meter_ring]},
        }],
    }), encoding="utf-8")
    rup_m = rupture.rupture_from_geojson(5.5, 37.0, 37.1, 0.3, f_m)
    assert rup_m.ztor == pytest.approx(0.1)
    assert max(q[:, 2].max() for q in rup_m.quads) == pytest.approx(0.5)
