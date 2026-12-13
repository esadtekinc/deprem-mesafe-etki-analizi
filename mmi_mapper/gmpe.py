"""OpenQuake hazardlib üzerinden yer hareketi tahmini (GMPE).

Varsayılan model: Kale, Akkar, Ansari & Hamzehloo (2015), Türkiye ve İran için
bölgesel GMPE — OpenQuake ``KaleEtAl2015Turkey`` sınıfı (Mw, Rjb, Vs30, rake).
"""

from __future__ import annotations

import functools
import importlib.util

import numpy as np

from .rupture import normalize_rake


def has_openquake() -> bool:
    """OpenQuake hazardlib modülünün kurulu olup olmadığını döndürür."""
    try:
        return importlib.util.find_spec("openquake") is not None and importlib.util.find_spec("openquake.hazardlib") is not None
    except ModuleNotFoundError:
        return False


@functools.lru_cache(maxsize=16)
def _get_gsim(gsim_name: str):
    if gsim_name == "KaleEtAl2015Turkey":
        from openquake.hazardlib.gsim.kale_2015 import KaleEtAl2015Turkey

        return KaleEtAl2015Turkey()
    from openquake.hazardlib import valid

    return valid.gsim(gsim_name)


def _ctx(mag, rake, rjb, vs30, rrup=None, rhypo=None, ztor=0.0, hypo_depth=10.0, dip=90.0, width=10.0):
    from openquake.hazardlib.contexts import RuptureContext

    n = len(rjb)
    ctx = RuptureContext()
    ctx.mag = float(mag)
    ctx.rake = normalize_rake(rake)
    ctx.ztor = float(ztor)
    ctx.hypo_depth = float(hypo_depth)
    ctx.dip = float(dip)
    ctx.width = float(width)
    ctx.rjb = np.asarray(rjb, float)
    ctx.rrup = np.asarray(rrup if rrup is not None else rjb, float)
    ctx.rhypo = np.asarray(rhypo if rhypo is not None else ctx.rrup, float)
    ctx.vs30 = np.broadcast_to(np.asarray(vs30, float), (n,)).copy()
    ctx.sids = np.arange(n)
    return ctx


def predict(gsim_name: str, imt: str, mag, rake, rjb, vs30, **kw):
    """Herhangi bir OpenQuake GSIM'i için (ln medyan, σ_toplam, τ, φ) döndürür."""
    rjb_arr = np.atleast_1d(np.asarray(rjb, float))
    if rjb_arr.size == 0:
        return (np.empty(0, dtype=float), np.empty(0, dtype=float),
                np.empty(0, dtype=float), np.empty(0, dtype=float))

    from openquake.hazardlib.contexts import get_mean_stds
    from openquake.hazardlib.imt import from_string

    gsim = _get_gsim(gsim_name)
    ms = get_mean_stds(gsim, _ctx(mag, rake, rjb_arr, vs30, **kw), [from_string(imt)])
    mean, sig, tau, phi = (ms[i][0] for i in range(4))
    return mean, sig, tau, phi


def kale2015_pgv(mag, rake, rjb, vs30, **kw):
    """Kale vd. (2015) Türkiye: ln PGV (cm/s) medyanı ve σ_lnPGV."""
    mean, sig, _, _ = predict("KaleEtAl2015Turkey", "PGV", mag, rake, rjb, vs30, **kw)
    return mean, sig
