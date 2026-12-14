"""OpenQuake hazardlib üzerinden yer hareketi tahmini (GMPE).

Desteklenen sığ kabuksal PGV modelleri:
* **Kale vd. (2015)** — Türkiye ve İran bölgesel GMPE: OpenQuake ``KaleEtAl2015Turkey``
  (Mw, Rjb, Vs30, rake; geometrik ortalama yatay bileşen).
* **Akkar, Sandıkkaya & Bommer (2014)** — Avrupa ve Orta Doğu / Türkiye (RESORCE) GMPE:
  OpenQuake ``AkkarEtAlRjb2014`` (Mw, Rjb, Vs30, rake; geometrik ortalama yatay bileşen).
* **Boore, Stewart, Seyhan & Atkinson (2014)** — NGA-West2 küresel aktif kabuk GMPE:
  OpenQuake ``BooreEtAl2014`` / ``BooreEtAl2014LowQ`` (Mw, Rjb, Vs30, rake; RotD50).
"""

from __future__ import annotations

import functools
import importlib.util

import numpy as np

from .rupture import normalize_rake

GMPE_GSIMS: dict[str, str] = {
    "kale2015": "KaleEtAl2015Turkey",
    "akkar2014": "AkkarEtAlRjb2014",
    "bssa14": "BooreEtAl2014",
}

GMPE_LABELS: dict[str, str] = {
    "kale2015": "Kale vd. 2015 (Türkiye)",
    "akkar2014": "Akkar vd. 2014 (ASB14, Rjb)",
    "bssa14": "Boore vd. 2014 (BSSA14)",
}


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
    if gsim_name == "AkkarEtAlRjb2014":
        from openquake.hazardlib.gsim.akkar_2014 import AkkarEtAlRjb2014

        return AkkarEtAlRjb2014()
    if gsim_name == "BooreEtAl2014":
        from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014

        return BooreEtAl2014()
    if gsim_name == "BooreEtAl2014LowQ":
        from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014LowQ

        return BooreEtAl2014LowQ()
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
    """Kale vd. (2015) Türkiye: (ln PGV [cm/s], σ_lnPGV, τ_lnPGV, φ_lnPGV)."""
    return predict("KaleEtAl2015Turkey", "PGV", mag, rake, rjb, vs30, **kw)


def akkar2014_pgv(mag, rake, rjb, vs30, **kw):
    """Akkar, Sandıkkaya & Bommer (2014) Rjb: (ln PGV [cm/s], σ_lnPGV, τ_lnPGV, φ_lnPGV)."""
    return predict("AkkarEtAlRjb2014", "PGV", mag, rake, rjb, vs30, **kw)


def boore2014_pgv(mag, rake, rjb, vs30, *, low_q: bool = False, **kw):
    """Boore vd. (2014) BSSA14: (ln PGV [cm/s], σ_lnPGV, τ_lnPGV, φ_lnPGV)."""
    gsim = "BooreEtAl2014LowQ" if low_q else "BooreEtAl2014"
    return predict(gsim, "PGV", mag, rake, rjb, vs30, **kw)


GMPES = {
    "kale2015": kale2015_pgv,
    "akkar2014": akkar2014_pgv,
    "bssa14": boore2014_pgv,
}


def predict_pgv(gmpe_key: str, mag, rake, rjb, vs30, **kw):
    """Kayıtlı bir GMPE anahtarı veya OpenQuake GSIM adı için (ln PGV, σ, τ, φ) döndürür."""
    if gmpe_key in GMPES:
        return GMPES[gmpe_key](mag, rake, rjb, vs30, **kw)
    return predict(gmpe_key, "PGV", mag, rake, rjb, vs30, **kw)
