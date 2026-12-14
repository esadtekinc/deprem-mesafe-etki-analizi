"""Senaryo hesabı: bir deprem + nokta listesi → model bazında MMI medyanı ve sigması."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import gmice, gmpe, ipe
from .rupture import Rupture, build_rupture, normalize_rake
from .site import assign_vs30

MODEL_LABELS = {
    "legacy": "Eski formül (doğrulanmamış)",
    "allen2012_rhyp": "Allen 2012 · Rhyp",
    "allen2012_rrup": "Allen 2012 · Rrup",
    "bayrak2019": "Bayrak 2019 · R3",
    "kale2015_wgrw12": "Kale 2015 → WGRW12",
    "kale2015_ba14": "Kale 2015 → Bilal & Askan 2014",
    "akkar2014_wgrw12": "Akkar 2014 → WGRW12",
    "akkar2014_ba14": "Akkar 2014 → Bilal & Askan 2014",
}


@dataclass
class Event:
    mag: float
    lat: float
    lon: float
    depth: float
    rake: float | None = None
    event_id: str = "senaryo"


def site_distances(rup: Rupture, lat, lon) -> pd.DataFrame:
    d = rup.distances(lat, lon)
    return pd.DataFrame(dict(lat=np.atleast_1d(lat), lon=np.atleast_1d(lon), **d))


def _parse_chain_model(name: str) -> tuple[str, str] | None:
    if "_" not in name:
        return None
    gmpe_key, gmice_key = name.split("_", 1)
    if gmpe_key in gmpe.GMPES and gmice_key in gmice.GMICES:
        return gmpe_key, gmice_key
    return None


def _predict_models_and_gmpe(
    mag: float,
    depth: float,
    rake: float,
    dist: pd.DataFrame,
    vs30,
    models=tuple(MODEL_LABELS),
    rupture_kw=None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Model bazında (MMI, σ_MMI) ile GMPE bazında (ln PGV, σ_ln, τ_ln, φ_ln) üretir."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    gmpe_out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    repi, rhyp, rjb, rrup = (dist[c].to_numpy(float) for c in ("repi", "rhyp", "rjb", "rrup"))
    if "legacy" in models:
        out["legacy"] = ipe.legacy_unverified(mag, repi, depth)
    if "allen2012_rhyp" in models:
        out["allen2012_rhyp"] = ipe.allen2012_rhyp(mag, rhyp)
    if "allen2012_rrup" in models:
        out["allen2012_rrup"] = ipe.allen2012_rrup(mag, rrup)
    if "bayrak2019" in models:
        out["bayrak2019"] = ipe.bayrak2019(mag, repi, depth, "R3")

    chains_by_gmpe: dict[str, list[tuple[str, str]]] = {}
    for m in models:
        parsed = _parse_chain_model(m)
        if parsed is not None:
            g_key, gmice_key = parsed
            chains_by_gmpe.setdefault(g_key, []).append((m, gmice_key))

    if chains_by_gmpe:
        if not gmpe.has_openquake() and out:
            warnings.warn("openquake kurulu değil; GMPE dalları atlanıyor.", RuntimeWarning, stacklevel=3)
            return out, gmpe_out
        r_kw = rupture_kw or {}
        for g_key, pairs in chains_by_gmpe.items():
            ln_pgv, sd_ln, tau_ln, phi_ln = gmpe.GMPES[g_key](mag, rake, rjb, vs30, **r_kw)
            gmpe_out[g_key] = (ln_pgv, sd_ln, tau_ln, phi_ln)
            for m, gmice_key in pairs:
                out[m] = gmice.propagate_gmice_gh(gmice.GMICES[gmice_key], ln_pgv, sd_ln)
    return out, gmpe_out


def predict_models(mag: float, depth: float, rake: float, dist: pd.DataFrame, vs30,
                   models=tuple(MODEL_LABELS), rupture_kw=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Her model için (MMI, σ_MMI) döndürür. ``dist`` repi/rhyp/rjb/rrup sütunlarını içermeli.

    GMPE → GMICE dallarında 21 noktalı Gauss–Hermite tümlemesi (:func:`gmice.propagate_gmice_gh`) kullanılır.
    """
    out, _ = _predict_models_and_gmpe(mag, depth, rake, dist, vs30, models=models, rupture_kw=rupture_kw)
    return out


def run_scenario(event: Event, lat, lon, vs30=None, rupture: Rupture | None = None, models=tuple(MODEL_LABELS),
                 vs30_raster=None, rupture_geojson=None):
    """Tam senaryo: kaynak geometrisi, Vs30, uzaklıklar ve tüm model tahminleri.

    Dönüş: (DataFrame, Rupture). DataFrame'de her model için ``<model>`` ve ``<model>_sd``,
    çalıştırılan her GMPE için de ``<gmpe>_ln_pgv``, ``<gmpe>_sd_ln``, ``<gmpe>_tau_ln``,
    ``<gmpe>_phi_ln`` sütunları bulunur.
    """
    rake = 0.0 if event.rake is None else normalize_rake(event.rake)
    rup = rupture or build_rupture(event.mag, event.lat, event.lon, event.depth, rake=event.rake,
                                   rupture_geojson=rupture_geojson)
    if rup.is_finite and event.rake is None:
        rake = normalize_rake(rup.rake)
    df = site_distances(rup, lat, lon)
    kw = {} if vs30_raster is None else {"raster": vs30_raster}
    v, vsrc = assign_vs30(df.lat.to_numpy(), df.lon.to_numpy(), given=vs30, **kw)
    df["vs30"] = v
    r_kw = dict(
        rrup=df["rrup"].to_numpy(float),
        rhypo=df["rhyp"].to_numpy(float),
        ztor=rup.ztor,
        dip=rup.dip,
        width=rup.width or 10.0,
        hypo_depth=event.depth,
    )
    preds, gmpe_stats = _predict_models_and_gmpe(event.mag, event.depth, rake, df, v, models, rupture_kw=r_kw)
    for k, (mu, sd) in preds.items():
        df[k] = mu
        df[f"{k}_sd"] = sd
    for g_key, (ln_pgv, sd_ln, tau_ln, phi_ln) in gmpe_stats.items():
        df[f"{g_key}_ln_pgv"] = ln_pgv
        df[f"{g_key}_sd_ln"] = sd_ln
        df[f"{g_key}_tau_ln"] = tau_ln
        df[f"{g_key}_phi_ln"] = phi_ln
    df.attrs.update(vs30_source=vsrc, rupture_source=rup.source, rake=rake)
    return df, rup
