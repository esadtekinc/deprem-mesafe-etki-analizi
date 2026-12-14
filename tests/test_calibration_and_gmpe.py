"""Faz 2 Paket 1 testleri: Gauss–Hermite yayılımı, olasılıksal kalibrasyon, τ/φ ve döngüselsiz ln(PGV) benchmark."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from mmi_mapper import benchmark as B
from mmi_mapper import events as E
from mmi_mapper import gmice, gmpe
from mmi_mapper import observations as O
from mmi_mapper.model import Event, run_scenario
from mmi_mapper.uncertainty import (
    LogicTree,
    add_uncertainty,
    mixture_cdf,
    mixture_crps,
    mixture_nll,
    mixture_pdf,
    mixture_pit,
)

_REQ_OQ = pytest.mark.skipif(not gmpe.has_openquake(), reason="openquake.hazardlib kurulu değil")


# ---------------------------------------------------------------------------
# 1) Gauss–Hermite GMPE → GMICE yayılımı
# ---------------------------------------------------------------------------
def test_gh_propagation_smooth_across_wgrw12_kink_and_matches_quad():
    # log10(PGV) = 0.53 büküm noktası etrafında ince tarama
    sd_ln = 0.5649
    lp_grid = 0.53 + np.linspace(-0.02, 0.02, 41)
    ln_grid = lp_grid * math.log(10.0)
    pgv_grid = np.exp(ln_grid)

    # Eski 1. derece Delta yöntemi bükümde büyük sıçrama yapar
    _, slope_old, sd_g_old = gmice.wgrw12_pgv(pgv_grid)
    sd_delta = gmice.chain_sigma(slope_old, sd_ln, sd_g_old)
    assert float(np.max(np.abs(np.diff(sd_delta)))) > 0.25

    # 21 noktalı Gauss–Hermite pürüzsüz ve monoton geçiş üretir
    mu_gh, sd_gh = gmice.propagate_gmice_gh(gmice.wgrw12_pgv, ln_grid, sd_ln)
    assert float(np.max(np.abs(np.diff(sd_gh)))) < 0.005
    assert float(np.max(np.abs(np.diff(mu_gh)))) < 0.01
    assert np.all(np.diff(mu_gh) > 0.0)
    assert np.all(np.diff(sd_gh) > 0.0)

    # Büküm tam noktasında scipy.integrate.quad ile doğrudan doğrulama ve yakınsama
    mu0 = 0.53 * math.log(10.0)
    mu_q, _ = quad(
        lambda y: float(gmice.wgrw12_pgv(math.exp(y))[0]) * norm.pdf(y, mu0, sd_ln),
        mu0 - 10 * sd_ln,
        mu0 + 10 * sd_ln,
        points=[mu0],
    )
    e2_q, _ = quad(
        lambda y: (float(gmice.wgrw12_pgv(math.exp(y))[0]) ** 2) * norm.pdf(y, mu0, sd_ln),
        mu0 - 10 * sd_ln,
        mu0 + 10 * sd_ln,
        points=[mu0],
    )
    sd_q = math.sqrt(max(e2_q - mu_q**2, 0.0) + gmice.WGRW12_PGV["SMMI"] ** 2)

    mid = len(lp_grid) // 2
    assert mu_gh[mid] == pytest.approx(mu_q, abs=0.01)
    assert sd_gh[mid] == pytest.approx(sd_q, abs=0.005)
    mu_61, sd_61 = gmice.propagate_gmice_gh(gmice.wgrw12_pgv, mu0, sd_ln, n_points=61)
    assert abs(float(mu_61) - mu_q) < abs(float(mu_gh[mid]) - mu_q)
    assert abs(float(sd_61) - sd_q) < abs(float(sd_gh[mid]) - sd_q)


def test_gh_propagation_ba14_clipped_region_converges_to_sigma_gmice():
    # PGV << 0.412 cm/s kırpılmış düz bölgede Var(g(Y)) → 0, sd → σ_GMICE (0.63)
    sd_ln = 0.68
    ln_low = np.log(np.array([1e-4, 1e-3, 1e-2]))
    _, slope_old, sd_g_old = gmice.bilal_askan2014_pgv(np.exp(ln_low))
    sd_delta = gmice.chain_sigma(slope_old, sd_ln, sd_g_old)
    assert np.all(sd_delta > 1.40)  # Eski yapay şişme

    mu_gh, sd_gh = gmice.propagate_gmice_gh("ba14", ln_low, sd_ln)
    np.testing.assert_allclose(mu_gh, 1.0, atol=1e-6)
    np.testing.assert_allclose(sd_gh, gmice.BILAL_ASKAN2014_SIGMA_ASSUMED, atol=1e-4)

    # Doğrusal iç bölgede (kırpma sınırından uzak) Delta yöntemi ile birebir örtüşmeli
    ln_lin = np.log(np.array([5.0, 10.0]))
    mu_lin, sd_lin = gmice.propagate_gmice_gh(gmice.bilal_askan2014_pgv, ln_lin, 0.25)
    m_ref, s_ref, g_ref = gmice.bilal_askan2014_pgv(np.exp(ln_lin))
    np.testing.assert_allclose(mu_lin, m_ref, atol=1e-6)
    np.testing.assert_allclose(sd_lin, gmice.chain_sigma(s_ref, 0.25, g_ref), atol=1e-6)

    # Sınır durumlar: boş dizi, σ=0, NaN ve negatif σ
    e_mu, e_sd = gmice.propagate_gmice_gh("wgrw12", np.empty(0), np.empty(0))
    assert e_mu.size == 0 and e_sd.size == 0
    z_mu, z_sd = gmice.propagate_gmice_gh("wgrw12", np.log(10.0), 0.0)
    assert float(z_mu) == pytest.approx(float(gmice.wgrw12_pgv(10.0)[0]), abs=1e-12)
    assert float(z_sd) == pytest.approx(gmice.WGRW12_PGV["SMMI"], abs=1e-12)
    nan_mu, nan_sd = gmice.propagate_gmice_gh("wgrw12", np.array([np.nan, 1.0]), np.array([0.5, -0.1]))
    assert np.all(np.isnan(nan_mu)) and np.all(np.isnan(nan_sd))


# ---------------------------------------------------------------------------
# 2) Normal ve Normal Karışım CRPS, NLL, PIT ve Brier analitik doğrulaması
# ---------------------------------------------------------------------------
def test_analytical_crps_nll_pit_for_standard_normal_and_mixture():
    # A) Standart Normal N(0, 1) üzerinde kapalı-form analitik değerler
    ys = np.array([-2.0, -0.5, 0.0, 1.0, 2.5])
    crps = mixture_crps(ys, [0.0], [1.0], [1.0])
    crps_exact = ys * (2.0 * norm.cdf(ys) - 1.0) + 2.0 * norm.pdf(ys) - 1.0 / math.sqrt(math.pi)
    np.testing.assert_allclose(crps, crps_exact, atol=1e-12)
    assert crps[2] == pytest.approx((math.sqrt(2.0) - 1.0) / math.sqrt(math.pi), abs=1e-12)

    nll = mixture_nll(ys, [0.0], [1.0], [1.0])
    nll_exact = 0.5 * math.log(2.0 * math.pi) + 0.5 * ys**2
    np.testing.assert_allclose(nll, nll_exact, atol=1e-12)

    pit = mixture_pit(ys, [0.0], [1.0], [1.0])
    np.testing.assert_allclose(pit, norm.cdf(ys), atol=1e-12)

    # B) İki bileşenli asimetrik Normal karışım için scipy.integrate.quad doğrulaması
    mus = [np.array([5.0, 5.0]), np.array([7.2, 7.2])]
    sds = [np.array([0.7, 0.7]), np.array([1.1, 1.1])]
    ws = [0.35, 0.65]
    y_mix = np.array([5.6, 8.1])

    crps_m = mixture_crps(y_mix, mus, sds, ws)
    nll_m = mixture_nll(y_mix, mus, sds, ws)
    pit_m = mixture_pit(y_mix, mus, sds, ws)
    pdf_m = mixture_pdf(y_mix, mus, sds, ws)
    cdf_m = mixture_cdf(y_mix, mus, sds, ws)

    for i, yi in enumerate(y_mix):
        f_cdf = lambda x: 0.35 * norm.cdf((x - 5.0) / 0.7) + 0.65 * norm.cdf((x - 7.2) / 1.1)
        f_pdf = 0.35 * norm.pdf(yi, 5.0, 0.7) + 0.65 * norm.pdf(yi, 7.2, 1.1)
        crps_num, _ = quad(lambda x: (f_cdf(x) - (1.0 if x >= yi else 0.0)) ** 2, -10.0, 25.0, points=[yi])
        assert crps_m[i] == pytest.approx(crps_num, abs=1e-8)
        assert nll_m[i] == pytest.approx(-math.log(f_pdf), abs=1e-12)
        assert pdf_m[i] == pytest.approx(f_pdf, abs=1e-12)
        assert pit_m[i] == pytest.approx(f_cdf(yi), abs=1e-12)
        assert cdf_m[i] == pytest.approx(pit_m[i], abs=1e-12)

    # C) Brier skoru analitik değerler
    assert B.brier_score([1.0, 0.0, 1.0], [1, 0, 1]) == pytest.approx(0.0)
    assert B.brier_score([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(0.25)
    assert B.brier_score([0.8, 0.2], [1.0, 0.0]) == pytest.approx(0.04)


def test_calibration_metrics_well_calibrated_normal_draws():
    rng = np.random.default_rng(2026)
    n = 3000
    mu, sd = 6.5, 1.0
    obs = rng.normal(mu, sd, size=n)
    df = pd.DataFrame({
        "allen2012_rhyp": np.full(n, mu),
        "allen2012_rhyp_sd": np.full(n, sd),
        "obs_mmi": obs,
        "finite_fault": np.zeros(n, dtype=bool),
    })
    tree = LogicTree(weights={"allen2012_rrup": 1.0})
    df = add_uncertainty(df, tree=tree, finite=False)
    cal = B.calibration_metrics(df, tree=tree)
    row = cal.iloc[0]
    assert row["N"] == n
    assert row["coverage_68"] == pytest.approx(0.68, abs=0.025)
    assert row["pit_mean"] == pytest.approx(0.50, abs=0.02)
    assert row["pit_std"] == pytest.approx(1.0 / math.sqrt(12.0), abs=0.02)
    assert row["pit_ks_p"] > 0.05
    # N(6.5, 1) için P(MMI >= 6.5) = 0.5 → beklenen Brier = 0.25
    assert row["brier_ge_7"] == pytest.approx(0.25, abs=0.01)
    # P(MMI >= 7.5) = 1 - Phi(1) ≈ 0.158655 → beklenen Brier = p*(1-p) ≈ 0.1335
    p8 = float(norm.sf(1.0))
    assert row["brier_ge_8"] == pytest.approx(p8 * (1.0 - p8), abs=0.015)


# ---------------------------------------------------------------------------
# 3) Kale 2015 / Akkar 2014 / BSSA14 τ ve φ tutarlılığı & çoklu-GMPE mantık ağacı
# ---------------------------------------------------------------------------
@_REQ_OQ
def test_gmpe_tau_phi_consistency_and_multi_gmpe_logic_tree():
    rjb = np.array([5.0, 25.0, 80.0, 200.0])
    vs30 = np.array([250.0, 400.0, 760.0, 1000.0])
    for fn in (gmpe.kale2015_pgv, gmpe.akkar2014_pgv, gmpe.boore2014_pgv):
        mean, sd, tau, phi = fn(7.2, 0.0, rjb, vs30)
        assert mean.shape == sd.shape == tau.shape == phi.shape == (4,)
        assert np.all(np.isfinite(mean))
        assert np.all((sd > 0) & (tau > 0) & (phi > 0))
        np.testing.assert_allclose(np.hypot(tau, phi), sd, atol=1e-6)

    # run_scenario çıktısında kale2015_tau_ln / kale2015_phi_ln ve akkar2014_* korunmalı
    ev = Event(mag=7.0, lat=38.4, lon=39.1, depth=10.0, event_id="test_ev")
    df, rup = run_scenario(ev, [38.5, 38.9], [39.2, 39.8], vs30=400.0)
    for gk in ("kale2015", "akkar2014"):
        for suf in ("_ln_pgv", "_sd_ln", "_tau_ln", "_phi_ln"):
            assert f"{gk}{suf}" in df.columns
        np.testing.assert_allclose(
            np.hypot(df[f"{gk}_tau_ln"], df[f"{gk}_phi_ln"]),
            df[f"{gk}_sd_ln"],
            atol=1e-6,
        )

    # Opsiyonel 6 dallı çoklu-GMPE mantık ağacı
    mt = LogicTree.multi_gmpe()
    w_pt = mt.effective(finite=False)
    w_fin = mt.effective(finite=True)
    assert sum(w_pt.values()) == pytest.approx(1.0)
    assert sum(w_fin.values()) == pytest.approx(1.0)
    assert "allen2012_rhyp" in w_pt and "allen2012_rrup" in w_fin
    assert w_fin["kale2015_wgrw12"] == pytest.approx(w_fin["akkar2014_wgrw12"])
    assert w_fin["kale2015_ba14"] == pytest.approx(w_fin["akkar2014_ba14"])
    assert w_fin["bayrak2019"] < 0.06

    out_m = add_uncertainty(df, tree=mt, finite=rup.is_finite)
    assert len(out_m.attrs["logic_tree_weights"]) == 6
    assert np.all(np.isfinite(out_m["lt_p50"])) and np.all(out_m["lt_p16"] < out_m["lt_p84"])


# ---------------------------------------------------------------------------
# 4) REML ayrıştırma ve doğrudan ln(PGV) GMPE benchmark'ı
# ---------------------------------------------------------------------------
def test_reml_residual_decomposition_matches_anova_and_identity():
    # Dengeli veri: REML == kapalı-form ANOVA
    rng = np.random.default_rng(7)
    n_ev, k = 30, 8
    b = rng.normal(0.0, 0.35, n_ev)
    r_bal = np.concatenate([0.15 + b[e] + rng.normal(0.0, 0.55, k) for e in range(n_ev)])
    g_bal = np.repeat([f"ev{i}" for i in range(n_ev)], k)
    res_bal = B.decompose_residuals_reml(r_bal, g_bal)

    mat = r_bal.reshape(n_ev, k)
    msw = float(np.sum((mat - mat.mean(axis=1, keepdims=True)) ** 2) / (n_ev * (k - 1)))
    msb = float(k * np.sum((mat.mean(axis=1) - r_bal.mean()) ** 2) / (n_ev - 1))
    assert res_bal["c0"] == pytest.approx(float(r_bal.mean()), abs=1e-6)
    assert res_bal["tau_emp"] == pytest.approx(math.sqrt(max((msb - msw) / k, 0.0)), abs=1e-5)
    assert res_bal["phi_emp"] == pytest.approx(math.sqrt(msw), abs=1e-5)
    np.testing.assert_allclose(r_bal, res_bal["c0"] + res_bal["delta_B_e"] + res_bal["delta_W_es"], atol=1e-12)

    # Dengesiz veri özdeşliği: R_es = c0 + δB_e + δW_es
    n_e = rng.integers(1, 10, size=25)
    b2 = rng.normal(0.0, 0.3, 25)
    r_unb = np.concatenate([-0.2 + b2[e] + rng.normal(0.0, 0.5, n_e[e]) for e in range(25)])
    g_unb = np.concatenate([np.full(n_e[e], f"e{e}") for e in range(25)])
    res_unb = B.decompose_residuals_reml(r_unb, g_unb)
    np.testing.assert_allclose(r_unb, res_unb["c0"] + res_unb["delta_B_e"] + res_unb["delta_W_es"], atol=1e-12)
    assert res_unb["sigma_emp"] == pytest.approx(math.hypot(res_unb["tau_emp"], res_unb["phi_emp"]), abs=1e-12)

    # Sınır durumlar: tek olay ve boş dizi
    one_ev = B.decompose_residuals_reml([0.1, -0.2, 0.4], ["e1", "e1", "e1"])
    assert np.isnan(one_ev["tau_emp"]) and np.isfinite(one_ev["phi_emp"])
    empty = B.decompose_residuals_reml([], [])
    assert empty["n_obs"] == 0 and np.isnan(empty["c0"])


@_REQ_OQ
def test_direct_ln_pgv_gmpe_benchmark_excludes_macroseismic_and_decomposes():
    # USGS Pazarcık: DYFI (pgv_cms=NaN) + enstrümantal (pgv_cms > 0) karışık küme
    evs = E.load_events()
    parts = []
    for eid in ("us6000jllz", "us6000jlqa"):
        ev = E.get_event(eid, evs)
        rup = E.event_rupture(eid, "auto", evs)
        res, _ = B.predict_for_observations(ev, E.usgs_observations(eid), rupture=rup)
        res["event_id"] = eid
        parts.append(res)
    df = pd.concat(parts, ignore_index=True)

    # k_tau_ln / k_phi_ln benchmark çıktısında mevcut olmalı
    assert {"kale2015_ln_pgv", "kale2015_sd_ln", "kale2015_tau_ln", "kale2015_phi_ln"} <= set(df.columns)
    assert {"akkar2014_ln_pgv", "akkar2014_sd_ln", "akkar2014_tau_ln", "akkar2014_phi_ln"} <= set(df.columns)

    n_inst = int((pd.to_numeric(df["pgv_cms"], errors="coerce") > 0).sum())
    assert n_inst < len(df) and n_inst > 0  # DYFI dışlanmalı

    pgv_m = B.pgv_gmpe_metrics(df)
    assert set(pgv_m["gmpe_key"]) == {"kale2015", "akkar2014"}
    assert (pgv_m["N"] == n_inst).all()
    assert (pgv_m["n_events"] == 2).all()
    for col in ("bias_ln", "reml_bias_ln", "rmse_ln", "phi_emp", "tau_model", "phi_model", "sigma_model", "coverage_68_ln", "nll_ln"):
        assert np.all(np.isfinite(pgv_m[col]))

    r_diag, ev_diag = B.pgv_gmpe_diagnostics(df, gmpe_key="kale2015")
    assert len(r_diag) == n_inst and len(ev_diag) == 2
    np.testing.assert_allclose(r_diag["ln_pgv_obs"], np.log(r_diag["pgv_cms"]), atol=1e-12)
    np.testing.assert_allclose(
        r_diag["res_ln_pgv"],
        r_diag["reml_bias_ln"] + r_diag["delta_B_e"] + r_diag["delta_W_es"],
        atol=1e-12,
    )

    # KOERI çok-olaylı enstrümantal küme
    koeri = O.load_koeri(min_mw=6.0)
    k_parts = []
    for eid in sorted(koeri["event_id"].unique())[:5]:
        sub = koeri[koeri["event_id"] == eid]
        r0 = sub.iloc[0]
        res_k, _ = B.predict_for_observations(
            Event(float(r0.mw), float(r0.ev_lat), float(r0.ev_lon), float(r0.ev_depth_km), event_id=eid),
            sub,
        )
        res_k["event_id"] = eid
        k_parts.append(res_k)
    k_df = pd.concat(k_parts, ignore_index=True)
    cal = B.calibration_metrics(k_df)
    assert len(cal) == 1 and 0.0 <= cal["coverage_68"].iloc[0] <= 1.0
    assert np.isfinite(cal["crps"].iloc[0]) and np.isfinite(cal["nll"].iloc[0])
