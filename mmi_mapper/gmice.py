"""Yer hareketi → şiddet dönüşüm denklemleri (GMICE), PGV tabanlı.

Kaynaklar
---------
* Worden, C.B., Gerstenberger, M.C., Rhoades, D.A., Wald, D.J. (2012). Probabilistic
  relationships between ground-motion parameters and MMI in California.
  BSSA 102(1), 204–221. doi:10.1785/0120110156
  Katsayılar: USGS ``esi-shakelib`` 1.2.1, ``esi_shakelib/gmice/wgrw12.py`` (WGRW12 sınıfı,
  PGV için ``_constants`` ve ``_constants2`` tabloları).
* Bilal, M., Askan, A. (2014). Relationships between felt intensity and recorded
  ground-motion parameters for Turkey. BSSA 104(1), 484–496. doi:10.1785/0120130093
  Denklem (makale özeti): MMI = 2.673 + 4.340·log10(PGV), PGV cm/s.

Bileşen notu: Kale vd. (2015) geometrik ortalama PGV verir. WGRW12 ve Bilal & Askan
kayıtların yatay bileşenleriyle türetilmiştir. Bileşen dönüşümü (ör. geometrik ortalama
→ büyük bileşen) burada uygulanmaz; bu, yaklaşık %10–20'lik bir PGV farkına,
yani ~0,1–0,3 MMI'lık sistematik bir sapmaya yol açabilir.
"""

from __future__ import annotations

import functools
import math

import numpy as np

LOG10E = np.log10(np.e)
DEFAULT_GH_POINTS = 21
_LN_PGV_EXP_CLIP = 100.0

# esi-shakelib WGRW12, PGV satırları
WGRW12_PGV = dict(C1=3.78, C2=1.47, C3=2.89, C4=3.16, C5=0.90, C6=0.00, C7=-0.18, T1=0.53, T2=4.56,
                  SMMI=0.63, SPGM=0.38)
WGRW12_PGV_LOW = dict(C1=4.62, C2=2.17, T1=-1.21, T2=2.0)

BILAL_ASKAN2014_PGV = dict(a=2.673, b=4.340)
# VARSAYIM: Bilal & Askan (2014) PGV denkleminin standart sapmasına birincil kaynaktan
# erişilemedi. Belirsizlik zincirinde WGRW12'nin PGV σ_MMI değeri (0.63) vekil olarak kullanılır.
BILAL_ASKAN2014_SIGMA_ASSUMED = 0.63


def wgrw12_pgv(pgv_cms, rrup_km=None, mag=None):
    """Worden vd. (2012) PGV→MMI. (MMI, dMMI/dlnPGV, σ_GMICE) döndürür.

    ``rrup_km`` ve ``mag`` verilirse makaledeki uzaklık/büyüklük düzeltme terimi
    (C5 + C6·log10 R + C7·M; R 10–300 km'ye, M 3.0–7.3'e kırpılır) eklenir.
    """
    c, c2 = WGRW12_PGV, WGRW12_PGV_LOW
    pgv = np.asarray(pgv_cms, dtype=float)
    lp = np.log10(np.maximum(pgv, 1e-12))
    mmi = np.where(lp < c2["T1"], c2["C1"] + c2["C2"] * lp,
                   np.where(lp < c["T1"], c["C1"] + c["C2"] * lp, c["C3"] + c["C4"] * lp))
    slope = np.where(lp < c2["T1"], c2["C2"], np.where(lp < c["T1"], c["C2"], c["C4"])) * LOG10E
    if rrup_km is not None and mag is not None:
        ldd = np.log10(np.clip(np.asarray(rrup_km, float), 10, 300))
        mmi = mmi + c["C5"] + c["C6"] * ldd + c["C7"] * np.clip(mag, 3.0, 7.3)
    mmi = np.clip(mmi, 1.0, 10.0)
    return mmi, slope, np.full_like(mmi, c["SMMI"])


def bilal_askan2014_pgv(pgv_cms):
    """Bilal & Askan (2014) Türkiye PGV→MMI. (MMI, dMMI/dlnPGV, σ_GMICE[varsayım]) döndürür."""
    k = BILAL_ASKAN2014_PGV
    pgv = np.asarray(pgv_cms, dtype=float)
    mmi = np.clip(k["a"] + k["b"] * np.log10(np.maximum(pgv, 1e-12)), 1.0, 10.0)
    slope = np.full_like(mmi, k["b"] * LOG10E)
    return mmi, slope, np.full_like(mmi, BILAL_ASKAN2014_SIGMA_ASSUMED)


GMICES = {"wgrw12": wgrw12_pgv, "ba14": bilal_askan2014_pgv}


def chain_sigma(slope, sigma_ln_pgv, sigma_gmice):
    """GMPE ve GMICE belirsizliklerinin birleşimi (birinci derece Delta yaklaşımı; geriye dönük uyumluluk).

    σ_MMI² = (dMMI/dlnPGV · σ_lnPGV)² + σ_GMICE²

    Not: Parçalı-doğrusal büküm (WGRW12 ``log10(PGV) = 0.53``) ve kırpma
    (BA14 ``PGV < 0.412 cm/s``) bölgelerinde pürüzsüz yayılım için
    :func:`propagate_gmice_gh` tercih edilir.
    """
    return np.sqrt((slope * sigma_ln_pgv) ** 2 + sigma_gmice**2)


@functools.lru_cache(maxsize=8)
def _gh_rule(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Hermite düğümleri ve normalleştirilmiş ağırlıkları (Σ w_k = 1)."""
    if int(n_points) < 1:
        raise ValueError(f"n_points en az 1 olmalıdır (verilen: {n_points}).")
    x, w = np.polynomial.hermite.hermgauss(int(n_points))
    return x, w / math.sqrt(math.pi)


def propagate_gmice_gh(
    gmice_fn,
    mu_ln_pgv,
    sigma_ln_pgv,
    *,
    n_points: int = DEFAULT_GH_POINTS,
    **gmice_kw,
) -> tuple[np.ndarray, np.ndarray]:
    """21 noktalı vektörel Gauss–Hermite tümlemesi ile pürüzsüz GMPE → GMICE yayılımı.

    ``Y = ln(PGV) ~ N(mu_ln_pgv, sigma_ln_pgv²)`` iken kırpılmış GMICE dönüşümü
    ``g(Y)`` için:

    * ``μ_MMI = E[g(Y)] = Σ w_k · g(μ + √2 · σ · x_k)``
    * ``σ_MMI = sqrt(Var(g(Y)) + E[σ_GMICE(Y)²])``

    hesaplanır. Kırpılmış düz bölgelerde (ör. BA14 ``PGV < 0.412 cm/s``) ``Var(g(Y)) → 0``
    olup yalnızca ``σ_GMICE`` kalır; WGRW12 büküm noktalarında (``log10(PGV) = -1.21, 0.53``)
    ise ``σ_MMI`` sıçramasız, pürüzsüz geçiş yapar.

    ``gmice_fn`` bir çağrılabilir (ör. ``wgrw12_pgv``) veya ``GMICES`` anahtarı (``"wgrw12"``,
    ``"ba14"``) olabilir.
    """
    fn = GMICES[gmice_fn] if isinstance(gmice_fn, str) else gmice_fn
    mu_raw = np.asarray(mu_ln_pgv, dtype=float)
    sd_raw = np.asarray(sigma_ln_pgv, dtype=float)
    mu, sd = np.broadcast_arrays(mu_raw, sd_raw)
    if mu.size == 0:
        return np.empty(mu.shape, dtype=float), np.empty(mu.shape, dtype=float)

    x, w = _gh_rule(n_points)
    valid = np.isfinite(mu) & np.isfinite(sd) & (sd >= 0.0)
    mu_s = np.where(valid, mu, 0.0)
    sd_s = np.where(valid, sd, 0.0)

    y_q = mu_s[..., None] + math.sqrt(2.0) * sd_s[..., None] * x
    pgv_q = np.exp(np.clip(y_q, -_LN_PGV_EXP_CLIP, _LN_PGV_EXP_CLIP))

    kw_q = {}
    for key, val in gmice_kw.items():
        if val is None:
            kw_q[key] = None
        else:
            arr = np.asarray(val, dtype=float)
            kw_q[key] = arr[..., None] if arr.ndim > 0 else arr

    mmi_q, _, sd_g_q = fn(pgv_q, **kw_q)
    mmi_q = np.asarray(mmi_q, dtype=float)
    sd_g_q = np.asarray(sd_g_q, dtype=float)

    mu_mmi = np.clip(np.sum(w * mmi_q, axis=-1), 1.0, 10.0)
    var_g = np.sum(w * (mmi_q - mu_mmi[..., None]) ** 2, axis=-1)
    var_gmice = np.sum(w * (sd_g_q**2), axis=-1)
    sd_mmi = np.sqrt(np.maximum(var_g + var_gmice, 0.0))

    mu_out = np.where(valid, mu_mmi, np.nan)
    sd_out = np.where(valid, sd_mmi, np.nan)
    return mu_out, sd_out
