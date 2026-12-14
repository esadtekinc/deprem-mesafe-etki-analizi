"""Model–gözlem karşılaştırması: artıklar, olasılıksal kalibrasyon, döngüselsiz ln(PGV) GMPE doğrulaması ve grafikler."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import kstest

from .gmpe import GMPE_LABELS
from .model import MODEL_LABELS, Event, run_scenario
from .rupture import build_rupture
from .uncertainty import (
    LogicTree,
    add_uncertainty,
    mixture_crps,
    mixture_nll,
    mixture_pit,
)

BENCH_MODELS = [
    "legacy",
    "allen2012_rhyp",
    "allen2012_rrup",
    "bayrak2019",
    "kale2015_wgrw12",
    "kale2015_ba14",
    "akkar2014_wgrw12",
    "akkar2014_ba14",
    "lt_mean",
    "lt_p50",
]
LABELS = {**MODEL_LABELS, "lt_mean": "Mantık ağacı (ortalama)", "lt_p50": "Mantık ağacı (medyan)"}
DIST_BINS = [0, 25, 50, 100, 200, 400, 1000, np.inf]
_GMPE_DIAG_SUFFIXES = ("_ln_pgv", "_sd_ln", "_tau_ln", "_phi_ln")


def predict_for_observations(event: Event, obs: pd.DataFrame, rupture=None, rupture_geojson=None, tree=None):
    """Gözlem noktalarında tüm modelleri çalıştırır ve artıkları (gözlem − tahmin) ekler."""
    rup = rupture or build_rupture(event.mag, event.lat, event.lon, event.depth, rake=event.rake,
                                   rupture_geojson=rupture_geojson)
    # Vs30 nokta bazında: gözlemde varsa o, yoksa raster / referans değer
    from .site import assign_vs30

    vs30, _ = assign_vs30(obs.lat.to_numpy(), obs.lon.to_numpy())
    if "vs30" in obs:
        given = obs["vs30"].to_numpy(float)
        vs30 = np.where(np.isfinite(given), given, vs30)
    pred, _ = run_scenario(event, obs.lat.to_numpy(), obs.lon.to_numpy(), vs30=vs30, rupture=rup)
    pred = add_uncertainty(pred, tree=tree, finite=rup.is_finite)
    keep = ["repi", "rhyp", "rjb", "rrup", "vs30"] + [
        c for c in pred.columns
        if c in BENCH_MODELS
        or c.endswith("_sd")
        or c.endswith(_GMPE_DIAG_SUFFIXES)
        or c.startswith("lt_")
        or c.startswith("p_ge")
    ]
    out = pd.concat([obs.reset_index(drop=True).drop(columns=["vs30"], errors="ignore"),
                     pred[keep].reset_index(drop=True)], axis=1)
    for m in BENCH_MODELS:
        if m in out:
            out[f"res_{m}"] = out["obs_mmi"] - out[m]
    out["event_id"] = out.get("event_id", event.event_id)
    out["mag"] = event.mag
    out["finite_fault"] = rup.is_finite
    return out, rup


def metrics(res: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """N, sapma (ortalama artık, gözlem − tahmin), RMSE, MAE, artık std."""
    rows = []
    groups = [("tümü", res)] if group is None else list(res.groupby(group, observed=True))
    for g, d in groups:
        for m in BENCH_MODELS:
            c = f"res_{m}"
            if c not in d:
                continue
            r = d[c].dropna()
            if r.empty:
                continue
            rows.append(dict(grup=g, model=LABELS[m], N=len(r), sapma=r.mean(), RMSE=np.sqrt((r**2).mean()),
                             MAE=r.abs().mean(), std=r.std(ddof=1) if len(r) > 1 else np.nan))
    return pd.DataFrame(rows)


def brier_score(probs, observed) -> float:
    """İkili olay için Brier skoru: mean((p − o)²)."""
    p = np.asarray(probs, dtype=float)
    o = np.asarray(observed, dtype=float)
    ok = np.isfinite(p) & np.isfinite(o)
    if not np.any(ok):
        return float("nan")
    return float(np.mean((p[ok] - o[ok]) ** 2))


def calibration_diagnostics(
    res: pd.DataFrame,
    tree: LogicTree | None = None,
    *,
    obs_col: str = "obs_mmi",
    finite: bool | None = None,
) -> pd.DataFrame:
    """Karışım dağılımı (`LogicTree`) için satır bazlı PIT, CRPS, NLL, %68 kapsam ve Brier tanıları."""
    meta_cols = [
        c for c in ("event_id", "event", "station", "source", "obs_type",
                    "rrup", "rjb", "vs30", "mag", "finite_fault", "qc_pass")
        if c in res.columns
    ]
    diag_cols = [
        "obs_mmi", "lt_mean", "lt_sd", "lt_p16", "lt_p50", "lt_p84",
        "p_ge_7", "p_ge_8", "in_p68", "pit", "crps", "nll",
        "obs_ge_7", "obs_ge_8", "brier_ge_7", "brier_ge_8",
    ]
    n = len(res)
    if n == 0:
        return pd.DataFrame(columns=meta_cols + diag_cols)

    use_tree = tree if tree is not None else LogicTree()
    if finite is not None:
        fin_flags = np.full(n, bool(finite), dtype=bool)
    elif "finite_fault" in res.columns:
        fin_flags = res["finite_fault"].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        fin_flags = np.zeros(n, dtype=bool)

    obs = pd.to_numeric(res[obs_col], errors="coerce").to_numpy(dtype=float)
    lt_mean = np.full(n, np.nan, dtype=float)
    lt_sd = np.full(n, np.nan, dtype=float)
    lt_p16 = np.full(n, np.nan, dtype=float)
    lt_p50 = np.full(n, np.nan, dtype=float)
    lt_p84 = np.full(n, np.nan, dtype=float)
    p_ge_7 = np.full(n, np.nan, dtype=float)
    p_ge_8 = np.full(n, np.nan, dtype=float)
    pit = np.full(n, np.nan, dtype=float)
    crps = np.full(n, np.nan, dtype=float)
    nll = np.full(n, np.nan, dtype=float)

    has_lt_cols = {"lt_mean", "lt_sd", "lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"} <= set(res.columns)
    for is_fin in (False, True):
        idx = np.flatnonzero(fin_flags == is_fin)
        if idx.size == 0:
            continue
        sub = res.iloc[idx]
        w = {k: v for k, v in use_tree.effective(is_fin).items() if k in sub.columns and f"{k}_sd" in sub.columns}
        s = sum(w.values())
        if not w or s <= 0:
            raise ValueError("Veri çerçevesinde mantık ağacıyla eşleşen model sütunu bulunamadı.")
        w = {k: v / s for k, v in w.items()}
        keys = list(w.keys())
        mus = [sub[k].to_numpy(float) for k in keys]
        sds = [sub[f"{k}_sd"].to_numpy(float) for k in keys]
        ws = [w[k] for k in keys]
        y_sub = obs[idx]

        pit[idx] = mixture_pit(y_sub, mus, sds, ws)
        crps[idx] = mixture_crps(y_sub, mus, sds, ws)
        nll[idx] = mixture_nll(y_sub, mus, sds, ws)

        if tree is None and has_lt_cols:
            lt_mean[idx] = sub["lt_mean"].to_numpy(float)
            lt_sd[idx] = sub["lt_sd"].to_numpy(float)
            lt_p16[idx] = sub["lt_p16"].to_numpy(float)
            lt_p50[idx] = sub["lt_p50"].to_numpy(float)
            lt_p84[idx] = sub["lt_p84"].to_numpy(float)
            p_ge_7[idx] = sub["p_ge_7"].to_numpy(float)
            p_ge_8[idx] = sub["p_ge_8"].to_numpy(float)
        else:
            unc = add_uncertainty(sub, tree=use_tree, finite=is_fin)
            lt_mean[idx] = unc["lt_mean"].to_numpy(float)
            lt_sd[idx] = unc["lt_sd"].to_numpy(float)
            lt_p16[idx] = unc["lt_p16"].to_numpy(float)
            lt_p50[idx] = unc["lt_p50"].to_numpy(float)
            lt_p84[idx] = unc["lt_p84"].to_numpy(float)
            p_ge_7[idx] = unc["p_ge_7"].to_numpy(float)
            p_ge_8[idx] = unc["p_ge_8"].to_numpy(float)

    cov_ok = np.isfinite(obs) & np.isfinite(lt_p16) & np.isfinite(lt_p84)
    in_p68 = np.where(cov_ok, ((obs >= lt_p16) & (obs <= lt_p84)).astype(float), np.nan)
    obs_ok = np.isfinite(obs)
    obs_ge_7 = np.where(obs_ok, (obs >= 6.5).astype(float), np.nan)
    obs_ge_8 = np.where(obs_ok, (obs >= 7.5).astype(float), np.nan)
    brier_ge_7 = np.where(np.isfinite(p_ge_7) & obs_ok, (p_ge_7 - obs_ge_7) ** 2, np.nan)
    brier_ge_8 = np.where(np.isfinite(p_ge_8) & obs_ok, (p_ge_8 - obs_ge_8) ** 2, np.nan)

    out = res[meta_cols].reset_index(drop=True).copy()
    out["obs_mmi"] = obs
    out["lt_mean"] = lt_mean
    out["lt_sd"] = lt_sd
    out["lt_p16"] = lt_p16
    out["lt_p50"] = lt_p50
    out["lt_p84"] = lt_p84
    out["p_ge_7"] = p_ge_7
    out["p_ge_8"] = p_ge_8
    out["in_p68"] = in_p68
    out["pit"] = pit
    out["crps"] = crps
    out["nll"] = nll
    out["obs_ge_7"] = obs_ge_7
    out["obs_ge_8"] = obs_ge_8
    out["brier_ge_7"] = brier_ge_7
    out["brier_ge_8"] = brier_ge_8
    return out


def calibration_metrics(
    res: pd.DataFrame,
    tree: LogicTree | None = None,
    *,
    group: str | None = None,
    obs_col: str = "obs_mmi",
    finite: bool | None = None,
    label: str = "Mantık ağacı (varsayılan, 4 dal)",
) -> pd.DataFrame:
    """Olasılıksal kalibrasyon özet tablosu: %68 kapsam, CRPS, NLL, PIT uniformluk ve Brier (≥VII, ≥VIII)."""
    diag = calibration_diagnostics(res, tree=tree, obs_col=obs_col, finite=finite)
    if group is not None and group not in diag.columns:
        diag[group] = res[group].to_numpy()
    groups = [("tümü", diag)] if group is None else list(diag.groupby(group, observed=True))
    rows = []
    for g, d in groups:
        pit_v = d["pit"].dropna().to_numpy(dtype=float)
        if pit_v.size == 0:
            continue
        cov_v = d["in_p68"].dropna().to_numpy(dtype=float)
        crps_v = d["crps"].dropna().to_numpy(dtype=float)
        nll_v = d["nll"].dropna().to_numpy(dtype=float)
        b7_v = d["brier_ge_7"].dropna().to_numpy(dtype=float)
        b8_v = d["brier_ge_8"].dropna().to_numpy(dtype=float)
        ks = kstest(pit_v, "uniform")
        rows.append(dict(
            grup=g,
            model=label,
            N=int(pit_v.size),
            coverage_68=float(np.mean(cov_v)) if cov_v.size else np.nan,
            crps=float(np.mean(crps_v)) if crps_v.size else np.nan,
            nll=float(np.mean(nll_v)) if nll_v.size else np.nan,
            pit_mean=float(np.mean(pit_v)),
            pit_std=float(np.std(pit_v, ddof=1)) if pit_v.size > 1 else np.nan,
            pit_ks_stat=float(ks.statistic),
            pit_ks_p=float(ks.pvalue),
            brier_ge_7=float(np.mean(b7_v)) if b7_v.size else np.nan,
            brier_ge_8=float(np.mean(b8_v)) if b8_v.size else np.nan,
            n_ge_7=int(np.nansum(d["obs_ge_7"])),
            n_ge_8=int(np.nansum(d["obs_ge_8"])),
        ))
    return pd.DataFrame(rows)


def decompose_residuals_reml(residuals, event_ids) -> dict:
    """Tek yönlü dengesiz karma-etkili REML ayrıştırması: R_es = c0 + δB_e + δW_es.

    Abrahamson & Youngs (1992) / Al Atik vd. (2010) tanımına uygun olarak:
    * ``c0``: GLS / REML genel ortalama sapması
    * ``tau_emp``: olay-arası standart sapma (τ)
    * ``phi_emp``: olay-içi standart sapma (φ)
    * ``delta_B_e``: her kayıt için olay-arası artık (BLUP)
    * ``delta_W_es``: her kayıt için olay-içi artık (``R_es − c0 − δB_e``)
    """
    r = np.asarray(residuals, dtype=float)
    g = np.asarray(event_ids)
    n = r.size
    if n == 0:
        return dict(
            c0=np.nan,
            tau_emp=np.nan,
            phi_emp=np.nan,
            sigma_emp=np.nan,
            n_obs=0,
            n_events=0,
            delta_B_e=np.empty(0, dtype=float),
            delta_W_es=np.empty(0, dtype=float),
            event_terms=pd.DataFrame(columns=["event_id", "n_records", "mean_res_ln", "delta_B_e"]),
        )
    if not np.all(np.isfinite(r)):
        raise ValueError("decompose_residuals_reml sonlu artık değerleri bekler.")

    uniq, inv = np.unique(g, return_inverse=True)
    n_events = len(uniq)
    n_e = np.bincount(inv).astype(float)
    r_bar = np.bincount(inv, weights=r) / n_e

    if n_events < 2:
        c0 = float(np.mean(r))
        phi = float(np.std(r, ddof=1)) if n > 1 else np.nan
        dbe_ev = np.zeros(n_events, dtype=float)
        dbe_row = np.zeros(n, dtype=float)
        dw_row = r - c0
        ev_df = pd.DataFrame(dict(event_id=uniq, n_records=n_e.astype(int), mean_res_ln=r_bar, delta_B_e=dbe_ev))
        return dict(
            c0=c0, tau_emp=np.nan, phi_emp=phi, sigma_emp=phi,
            n_obs=n, n_events=n_events, delta_B_e=dbe_row, delta_W_es=dw_row, event_terms=ev_df,
        )

    if n <= n_events:
        c0 = float(np.mean(r))
        sig = float(np.std(r, ddof=1)) if n > 1 else np.nan
        ev_df = pd.DataFrame(dict(
            event_id=uniq, n_records=n_e.astype(int), mean_res_ln=r_bar,
            delta_B_e=np.full(n_events, np.nan, dtype=float),
        ))
        return dict(
            c0=c0, tau_emp=np.nan, phi_emp=np.nan, sigma_emp=sig,
            n_obs=n, n_events=n_events,
            delta_B_e=np.full(n, np.nan, dtype=float),
            delta_W_es=np.full(n, np.nan, dtype=float),
            event_terms=ev_df,
        )

    ssw = float(np.sum((r - r_bar[inv]) ** 2))

    def _neg2_reml(gamma: float) -> float:
        v = n_e / (1.0 + n_e * gamma)
        v_sum = float(np.sum(v))
        c0_g = float(np.sum(v * r_bar) / v_sum)
        q = ssw + float(np.sum(v * (r_bar - c0_g) ** 2))
        phi2 = max(q / (n - 1.0), 1e-30)
        return (n - 1.0) * math.log(phi2) + float(np.sum(np.log1p(n_e * gamma))) + math.log(v_sum)

    opt = minimize_scalar(lambda u: _neg2_reml(math.expm1(u)), bounds=(0.0, 20.0), method="bounded")
    gam_opt = math.expm1(float(opt.x))
    if _neg2_reml(0.0) <= _neg2_reml(gam_opt):
        gam_opt = 0.0

    v = n_e / (1.0 + n_e * gam_opt)
    c0 = float(np.sum(v * r_bar) / np.sum(v))
    q = ssw + float(np.sum(v * (r_bar - c0) ** 2))
    phi2 = max(q / (n - 1.0), 0.0)
    tau2 = gam_opt * phi2
    tau_emp = math.sqrt(tau2)
    phi_emp = math.sqrt(phi2)
    sigma_emp = math.hypot(tau_emp, phi_emp)

    shrink = (n_e * gam_opt) / (1.0 + n_e * gam_opt)
    dbe_ev = shrink * (r_bar - c0)
    dbe_row = dbe_ev[inv]
    dw_row = r - c0 - dbe_row
    ev_df = pd.DataFrame(dict(event_id=uniq, n_records=n_e.astype(int), mean_res_ln=r_bar, delta_B_e=dbe_ev))
    return dict(
        c0=c0,
        tau_emp=tau_emp,
        phi_emp=phi_emp,
        sigma_emp=sigma_emp,
        n_obs=n,
        n_events=n_events,
        delta_B_e=dbe_row,
        delta_W_es=dw_row,
        event_terms=ev_df,
    )


def pgv_gmpe_diagnostics(
    res: pd.DataFrame,
    gmpe_key: str = "kale2015",
    *,
    pgv_col: str = "pgv_cms",
    event_col: str = "event_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Enstrümantal PGV kayıtlarında (``pgv_cms > 0``) GMICE çevrimi olmadan ln(PGV) artık ve δB_e/δW_es tanıları."""
    ln_col = f"{gmpe_key}_ln_pgv"
    sd_col = f"{gmpe_key}_sd_ln"
    tau_col = f"{gmpe_key}_tau_ln"
    phi_col = f"{gmpe_key}_phi_ln"
    row_cols = [
        "gmpe", "event_id", "pgv_cms", "ln_pgv_obs", "pred_ln_pgv", "pred_sd_ln",
        "pred_tau_ln", "pred_phi_ln", "res_ln_pgv", "reml_bias_ln", "delta_B_e", "delta_W_es", "z_ln_pgv",
    ]
    ev_cols = ["gmpe", "event_id", "n_records", "mean_res_ln", "delta_B_e"]
    if pgv_col not in res.columns or ln_col not in res.columns:
        return pd.DataFrame(columns=row_cols), pd.DataFrame(columns=ev_cols)

    pgv_vals = pd.to_numeric(res[pgv_col], errors="coerce").to_numpy(dtype=float)
    pred_ln = pd.to_numeric(res[ln_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(pgv_vals) & (pgv_vals > 0.0) & np.isfinite(pred_ln)
    if not np.any(valid):
        return pd.DataFrame(columns=row_cols), pd.DataFrame(columns=ev_cols)

    sub = res.loc[valid].reset_index(drop=True)
    pgv_v = pgv_vals[valid]
    ln_obs = np.log(pgv_v)
    ln_pred = pred_ln[valid]
    res_ln = ln_obs - ln_pred
    sd_ln = pd.to_numeric(sub[sd_col], errors="coerce").to_numpy(dtype=float) if sd_col in sub else np.full(len(sub), np.nan)
    tau_ln = pd.to_numeric(sub[tau_col], errors="coerce").to_numpy(dtype=float) if tau_col in sub else np.full(len(sub), np.nan)
    phi_ln = pd.to_numeric(sub[phi_col], errors="coerce").to_numpy(dtype=float) if phi_col in sub else np.full(len(sub), np.nan)
    ev_ids = sub[event_col].astype(str).to_numpy() if event_col in sub.columns else np.full(len(sub), "senaryo")

    reml = decompose_residuals_reml(res_ln, ev_ids)

    meta_cols = [c for c in ("event", "station", "source", "rjb", "rrup", "vs30", "mag", "qc_pass") if c in sub.columns]
    row_df = pd.DataFrame({"gmpe": gmpe_key, "event_id": ev_ids})
    for c in meta_cols:
        row_df[c] = sub[c].to_numpy()
    row_df["pgv_cms"] = pgv_v
    row_df["ln_pgv_obs"] = ln_obs
    row_df["pred_ln_pgv"] = ln_pred
    row_df["pred_sd_ln"] = sd_ln
    row_df["pred_tau_ln"] = tau_ln
    row_df["pred_phi_ln"] = phi_ln
    row_df["res_ln_pgv"] = res_ln
    row_df["reml_bias_ln"] = reml["c0"]
    row_df["delta_B_e"] = reml["delta_B_e"]
    row_df["delta_W_es"] = reml["delta_W_es"]
    with np.errstate(divide="ignore", invalid="ignore"):
        row_df["z_ln_pgv"] = np.where(np.isfinite(sd_ln) & (sd_ln > 0.0), res_ln / sd_ln, np.nan)

    ev_df = reml["event_terms"].copy()
    ev_df.insert(0, "gmpe", gmpe_key)
    if "mag" in sub.columns:
        mag_by_ev = sub.assign(_ev=ev_ids).groupby("_ev")["mag"].first()
        ev_df["mag"] = ev_df["event_id"].map(mag_by_ev)
    return row_df, ev_df


def pgv_gmpe_metrics(
    res: pd.DataFrame,
    gmpe_keys: tuple[str, ...] = ("kale2015", "akkar2014"),
    *,
    pgv_col: str = "pgv_cms",
    event_col: str = "event_id",
    group: str | None = None,
) -> pd.DataFrame:
    """Doğrudan ln(PGV) uzayında döngüselsiz GMPE doğrulama ve REML τ/φ özet tablosu."""
    groups = [("tümü", res)] if group is None else list(res.groupby(group, observed=True))
    rows = []
    for g, d in groups:
        for gk in gmpe_keys:
            row_df, ev_df = pgv_gmpe_diagnostics(d, gmpe_key=gk, pgv_col=pgv_col, event_col=event_col)
            if row_df.empty:
                continue
            r = row_df["res_ln_pgv"].to_numpy(dtype=float)
            sd = row_df["pred_sd_ln"].to_numpy(dtype=float)
            tau_m = row_df["pred_tau_ln"].to_numpy(dtype=float)
            phi_m = row_df["pred_phi_ln"].to_numpy(dtype=float)
            reml = decompose_residuals_reml(r, row_df["event_id"].to_numpy())
            sd_ok = np.isfinite(sd) & (sd > 0.0)
            cov68 = float(np.mean(np.abs(r[sd_ok]) <= sd[sd_ok])) if np.any(sd_ok) else np.nan
            nll_ln = (
                float(np.mean(0.5 * np.log(2.0 * math.pi * (sd[sd_ok] ** 2)) + 0.5 * (r[sd_ok] / sd[sd_ok]) ** 2))
                if np.any(sd_ok)
                else np.nan
            )
            rows.append(dict(
                grup=g,
                gmpe_key=gk,
                gmpe=GMPE_LABELS.get(gk, gk),
                N=int(len(r)),
                n_events=int(len(ev_df)),
                bias_ln=float(np.mean(r)),
                reml_bias_ln=float(reml["c0"]),
                rmse_ln=float(np.sqrt(np.mean(r**2))),
                mae_ln=float(np.mean(np.abs(r))),
                std_total_ln=float(np.std(r, ddof=1)) if len(r) > 1 else np.nan,
                tau_emp=float(reml["tau_emp"]),
                phi_emp=float(reml["phi_emp"]),
                sigma_emp=float(reml["sigma_emp"]),
                tau_model=float(np.nanmean(tau_m)) if np.any(np.isfinite(tau_m)) else np.nan,
                phi_model=float(np.nanmean(phi_m)) if np.any(np.isfinite(phi_m)) else np.nan,
                sigma_model=float(np.nanmean(sd)) if np.any(sd_ok) else np.nan,
                coverage_68_ln=cov68,
                nll_ln=nll_ln,
            ))
    return pd.DataFrame(rows)


def plot_residuals(res: pd.DataFrame, path: Path, title: str, models=("legacy", "allen2012_rrup", "kale2015_wgrw12",
                                                                         "lt_mean"), xcol="rrup", xlabel="Rrup (km)"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in models if f"res_{m}" in res]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        r = res[f"res_{m}"]
        for src, d in res.groupby("source"):
            ax.scatter(d[xcol], d[f"res_{m}"], s=14, alpha=0.6, label=src)
        x = res[xcol].to_numpy(float)
        if len(res) >= 10 and xcol in ("rrup", "rjb", "repi", "rhyp"):
            edges = np.array(DIST_BINS, float)
            idx = np.digitize(x, edges)
            cx, cy = [], []
            for k in np.unique(idx):
                sel = idx == k
                if sel.sum() >= 3:
                    cx.append(np.median(x[sel]))
                    cy.append(r[sel].mean())
            ax.plot(cx, cy, "k-o", ms=4, lw=1.5, label="bölme ortalaması")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_title(f"{LABELS[m]}\nsapma {r.mean():+.2f} · RMSE {np.sqrt((r**2).mean()):.2f}", fontsize=9)
        if xcol in ("rrup", "rjb", "repi", "rhyp"):
            from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 1000]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Artık: gözlem − tahmin (MMI)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_obs_vs_pred(res: pd.DataFrame, path: Path, title: str, models=("legacy", "allen2012_rrup", "kale2015_wgrw12",
                                                                          "lt_mean")):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in models if m in res]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        ax.scatter(res[m], res["obs_mmi"], s=14, alpha=0.6)
        lo, hi = 1, 10
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(LABELS[m], fontsize=9)
        ax.set_xlabel("Tahmin (MMI)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Gözlem (MMI)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
