"""Belirsizlik: çeyreklikler, aşma olasılıkları, olasılıksal skorlar ve mantık ağacı.

Her model, bir noktadaki MMI'yı N(μ, σ) normal dağılımıyla tanımlar (IPE'lerde σ doğrudan
makaleden; GMPE+GMICE zincirinde 21 noktalı Gauss–Hermite tümlemesi ile
μ_MMI = E[g(Y)], σ_MMI² = Var(g(Y)) + σ_GMICE²).

Mantık ağacı, dalların ağırlıklı karışımıdır (epistemik + aleatorik belirsizlik):
    F(x) = Σ_i w_i · Φ((x − μ_i)/σ_i)
Geçersiz (``NaN`` / sonlu olmayan) bir dal satır bazında dışarıda bırakılır ve kalan geçerli
daların ağırlıkları toplamı 1 olacak biçimde yeniden normalize edilir.

%16 / %50 / %84 değerleri bu karışımın ters dağılım fonksiyonundan sayısal olarak bulunur ve
fiziksel MMI ölçeği ``[1.0, 10.0]`` içine kırpılır (``lt_mean``, ``lt_p16``, ``lt_p50``, ``lt_p84``).

Sınıf aşma olasılıkları ``scale.py`` ve ``exposure.py`` (``PAGER_BINS``) sınıf sınırlarıyla
tutarlıdır: tam sayı ``k`` MMI sınıfı ``[k − 0.5, k + 0.5)`` aralığına karşılık geldiğinden
(ör. MMI VII = ``[6.5, 7.5)``, MMI VIII = ``[7.5, 8.5)``),
    P(MMI sınıfı ≥ k) = P(MMI ≥ k − 0.5) = Σ_i w_i · [1 − Φ((k − 0.5 − μ_i)/σ_i)]
biçiminde hesaplanır (``p_ge_7`` → 6.5, ``p_ge_8`` → 7.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

Q16, Q50, Q84 = 0.16, 0.50, 0.84
MMI_MIN, MMI_MAX = 1.0, 10.0

DEFAULT_WEIGHTS: dict[str, float] = {
    "allen2012_rrup": 0.30,
    "kale2015_wgrw12": 0.30,
    "kale2015_ba14": 0.20,
    "bayrak2019": 0.20,
}

# Opsiyonel çoklu-GMPE mantık ağacı: tek-GMPE (Kale 2015) çift sayımını kırmak için
# 0.50 GMPE+GMICE toplam ağırlığı Kale 2015 (%50) ve Akkar 2014 ASB14 (%50) arasında
# simetrik bölünür; IPE ve GMICE oranları varsayılan ağaçla aynı kalır.
MULTI_GMPE_WEIGHTS: dict[str, float] = {
    "allen2012_rrup": 0.30,
    "kale2015_wgrw12": 0.15,
    "kale2015_ba14": 0.10,
    "akkar2014_wgrw12": 0.15,
    "akkar2014_ba14": 0.10,
    "bayrak2019": 0.20,
}


@dataclass
class LogicTree:
    """Model ağırlıkları. Toplamları 1'e normalize edilir.

    Varsayılan 4 dal (uzman yargısı; ``docs/logic_tree.md``):
    * ``allen2012_rrup`` 0.30 — küresel, yayımlanmış σ'sı olan IPE. Sonlu fay senaryolarında
      (``finite=True``) ``allen2012_rrup`` korunur; nokta kaynaklarda (``finite=False``)
      otomatik olarak hiposantral sürüm ``allen2012_rhyp`` ile değiştirilir.
    * ``kale2015_wgrw12`` 0.30 — Türkiye GMPE'si + zemin (Vs30) + ShakeMap'in varsayılan GMICE'si.
    * ``kale2015_ba14`` 0.20 — Türkiye GMPE'si + Türkiye GMICE'si; σ_GMICE varsayım olduğu için daha düşük.
    * ``bayrak2019`` 0.20 — Türkiye IPE'si; ancak episantral uzaklık kullandığı için sonlu fay
      senaryolarında (Mw ≥ 6.5) ağırlığı 0.05'e indirilir ve fark diğer dallara orantılı dağıtılır.

    Opsiyonel 6 dallı çoklu-GMPE yapılandırması (:meth:`multi_gmpe`) GMPE ağırlığını
    ``KaleEtAl2015Turkey`` ve ``AkkarEtAlRjb2014`` (ASB14) arasında eşit böler.
    """

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    finite_fault_bayrak_weight: float = 0.05

    @classmethod
    def multi_gmpe(cls, finite_fault_bayrak_weight: float = 0.05) -> LogicTree:
        """Kale 2015 + Akkar 2014 (ASB14) çoklu-GMPE mantık ağacı ön ayarı."""
        return cls(weights=dict(MULTI_GMPE_WEIGHTS), finite_fault_bayrak_weight=finite_fault_bayrak_weight)

    def effective(self, finite: bool) -> dict[str, float]:
        w = dict(self.weights)
        if not finite and "allen2012_rrup" in w:
            swapped: dict[str, float] = {}
            for k, v in w.items():
                target = "allen2012_rhyp" if k == "allen2012_rrup" else k
                swapped[target] = swapped.get(target, 0.0) + v
            w = swapped
        if finite and "bayrak2019" in w:
            w["bayrak2019"] = min(w["bayrak2019"], self.finite_fault_bayrak_weight)
        s = sum(w.values())
        if s <= 0:
            raise ValueError("Mantık ağacında en az bir dalın ağırlığı sıfırdan büyük olmalı.")
        return {k: v / s for k, v in w.items()}


def normal_quantiles(mu, sd, qs=(Q16, Q50, Q84)):
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    return [mu + norm.ppf(q) * sd for q in qs]


def exceedance(mu, sd, level: float):
    """P(X ≥ level) = 1 − Φ((level − μ)/σ) sürekli aşma olasılığı."""
    return norm.sf((level - np.asarray(mu, float)) / np.asarray(sd, float))


def _prepare_mixture(mus, sds, ws):
    """Karışım dallarını hizalar, geçersiz (NaN / σ ≤ 0) girdileri maskeler ve ağırlıkları normalize eder."""
    M = np.stack([np.asarray(m, dtype=float) for m in mus], axis=0)
    S = np.stack([np.asarray(s, dtype=float) for s in sds], axis=0)
    M, S = np.broadcast_arrays(M, S)
    W_raw = np.asarray(ws, dtype=float)
    if W_raw.ndim == 1:
        W_raw = W_raw.reshape((W_raw.shape[0],) + (1,) * (M.ndim - 1))
    W_raw = np.broadcast_to(W_raw, M.shape)
    valid = np.isfinite(M) & np.isfinite(S) & (S > 0.0) & np.isfinite(W_raw) & (W_raw > 0.0)
    W_eff = np.where(valid, W_raw, 0.0)
    W_sum = W_eff.sum(axis=0)
    has_valid = W_sum > 0.0
    W = np.divide(W_eff, W_sum[None, ...], out=np.zeros_like(W_eff), where=has_valid[None, ...])
    M_safe = np.where(valid, M, 0.0)
    S_safe = np.where(valid, S, 1.0)
    return M, S, valid, W, has_valid, M_safe, S_safe


def _align_x_with_mixture(x, M_safe, S_safe, W, has_valid):
    x_arr = np.asarray(x, dtype=float)
    if M_safe.ndim == 1 and x_arr.ndim >= 1:
        extra = (1,) * x_arr.ndim
        M_safe = M_safe.reshape((M_safe.shape[0],) + extra)
        S_safe = S_safe.reshape((S_safe.shape[0],) + extra)
        W = W.reshape((W.shape[0],) + extra)
        has_valid = np.broadcast_to(has_valid, x_arr.shape)
    else:
        x_arr, has_valid = np.broadcast_arrays(x_arr, has_valid)
    return x_arr, M_safe, S_safe, W, has_valid


def mixture_cdf(x, mus, sds, ws):
    """Normal karışım dağılımının birikimli dağılım fonksiyonu F_mix(x)."""
    if not mus or np.asarray(mus[0]).size == 0:
        return np.empty(0, dtype=float)
    _, _, _, W, has_valid, M_safe, S_safe = _prepare_mixture(mus, sds, ws)
    x_arr, M_safe, S_safe, W, has_valid = _align_x_with_mixture(x, M_safe, S_safe, W, has_valid)
    x_ok = np.isfinite(x_arr)
    x_safe = np.where(x_ok, x_arr, 0.0)
    cdf = np.sum(W * norm.cdf((x_safe[None, ...] - M_safe) / S_safe), axis=0)
    return np.where(has_valid & x_ok, cdf, np.nan)


def mixture_logpdf(x, mus, sds, ws):
    """Normal karışım dağılımının log-yoğunluğu: log Σ_i w_i · N(x | μ_i, σ_i²)."""
    if not mus or np.asarray(mus[0]).size == 0:
        return np.empty(0, dtype=float)
    _, _, _, W, has_valid, M_safe, S_safe = _prepare_mixture(mus, sds, ws)
    x_arr, M_safe, S_safe, W, has_valid = _align_x_with_mixture(x, M_safe, S_safe, W, has_valid)
    x_ok = np.isfinite(x_arr)
    x_safe = np.where(x_ok, x_arr, 0.0)
    log_comp = norm.logpdf(x_safe[None, ...], loc=M_safe, scale=S_safe)
    with np.errstate(divide="ignore"):
        log_w = np.where(W > 0.0, np.log(W), -np.inf)
    lp = logsumexp(log_w + log_comp, axis=0)
    return np.where(has_valid & x_ok, lp, np.nan)


def mixture_pdf(x, mus, sds, ws):
    """Normal karışım dağılımının olasılık yoğunluk fonksiyonu p_mix(x)."""
    return np.exp(mixture_logpdf(x, mus, sds, ws))


def mixture_nll(y, mus, sds, ws):
    """Normal karışım dağılımı için negatif log-olabilirlik: −log Σ_i w_i · N(y | μ_i, σ_i²)."""
    return -mixture_logpdf(y, mus, sds, ws)


def mixture_pit(y, mus, sds, ws):
    """Probability Integral Transform: u = F_mix(y) ∈ [0, 1]."""
    return mixture_cdf(y, mus, sds, ws)


def _expected_abs_normal(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """X ~ N(mu, sigma²) için E[|X|] = mu·(2Φ(mu/σ) − 1) + 2σ·φ(mu/σ)."""
    pos = sigma > 0.0
    s_safe = np.where(pos, sigma, 1.0)
    z = np.where(pos, mu / s_safe, 0.0)
    val = mu * (2.0 * norm.cdf(z) - 1.0) + 2.0 * s_safe * norm.pdf(z)
    return np.where(pos, val, np.abs(mu))


def mixture_crps(y, mus, sds, ws):
    """Normal karışım dağılımı için kapalı-form analitik CRPS (Grimit vd. 2006, Denk. 5).

    CRPS(F, y) = Σ_m w_m A(y − μ_m, σ_m²) − 1/2 · Σ_m Σ_n w_m w_n A(μ_m − μ_n, σ_m² + σ_n²),
    burada A(μ, σ²) = E[|X|], X ~ N(μ, σ²).
    """
    if not mus or np.asarray(mus[0]).size == 0:
        return np.empty(0, dtype=float)
    _, _, _, W, has_valid, M_safe, S_safe = _prepare_mixture(mus, sds, ws)
    y_arr, M_safe, S_safe, W, has_valid = _align_x_with_mixture(y, M_safe, S_safe, W, has_valid)
    y_ok = np.isfinite(y_arr)
    y_safe = np.where(y_ok, y_arr, 0.0)
    term1 = np.sum(W * _expected_abs_normal(y_safe[None, ...] - M_safe, S_safe), axis=0)
    dmu = M_safe[:, None, ...] - M_safe[None, :, ...]
    dsd = np.hypot(S_safe[:, None, ...], S_safe[None, :, ...])
    ww = W[:, None, ...] * W[None, :, ...]
    term2 = 0.5 * np.sum(ww * _expected_abs_normal(dmu, dsd), axis=(0, 1))
    crps = np.maximum(term1 - term2, 0.0)
    return np.where(has_valid & y_ok, crps, np.nan)


def mixture_quantile(p: float, mus, sds, ws, tol=1e-4, clip: tuple[float, float] | None = (MMI_MIN, MMI_MAX)):
    """Karışım dağılımının p-çeyreği (vektörel ikiye bölme; NaN dallar dışlanır, varsayılan [1, 10] kırpılır)."""
    if not mus or np.asarray(mus[0]).size == 0:
        return np.empty(0, dtype=float)
    M, S, valid, W, has_valid, M_safe, S_safe = _prepare_mixture(mus, sds, ws)
    if not np.any(has_valid):
        return np.full(M.shape[1:], np.nan, dtype=float)
    lo = np.where(valid, M - 6.0 * S, np.inf).min(axis=0)
    hi = np.where(valid, M + 6.0 * S, -np.inf).max(axis=0)
    lo = np.where(has_valid, lo, 0.0)
    hi = np.where(has_valid, hi, 0.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = np.sum(W * norm.cdf((mid[None, ...] - M_safe) / S_safe), axis=0)
        below = cdf < p
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if float(np.max((hi - lo)[has_valid])) < tol:
            break
    res = 0.5 * (lo + hi)
    if clip is not None:
        res = np.clip(res, clip[0], clip[1])
    return np.where(has_valid, res, np.nan)


def add_uncertainty(df: pd.DataFrame, tree: LogicTree | None = None, finite: bool = False,
                    levels=(7, 8)) -> pd.DataFrame:
    """Model sütunlarından mantık ağacı ve model bazında çeyreklik/aşma sütunları üretir.

    Eklenen sütunlar: ``<model>_p16/_p84``, ``lt_mean``, ``lt_sd``, ``lt_p16``, ``lt_p50``, ``lt_p84``,
    ``p_ge_7``, ``p_ge_8`` (mantık ağacı).

    * ``lt_mean``, ``lt_p16``, ``lt_p50`` ve ``lt_p84`` fiziksel ``[1.0, 10.0]`` MMI aralığına kırpılır.
    * Bir dal ``NaN`` (veya sonlu olmayan / ``σ ≤ 0``) döndürürse satır bazında dışarıda bırakılır ve
      kalan geçerli dalların ağırlıkları yeniden 1'e normalize edilir.
    * ``p_ge_<k>`` sütunları ``scale.py`` ve ``exposure.py`` (``PAGER_BINS``) sınıf alt sınırlarını
      kullanır: ``p_ge_7 = P(MMI ≥ 6.5)`` (MMI VII = ``[6.5, 7.5)``) ve ``p_ge_8 = P(MMI ≥ 7.5)``
      (MMI VIII = ``[7.5, 8.5)``); genel olarak eşik ``k − 0.5``tir.
    """
    tree = tree or LogicTree()
    w = {k: v for k, v in tree.effective(finite).items() if k in df and f"{k}_sd" in df}
    s = sum(w.values())
    if not w or s <= 0:
        raise ValueError("Veri çerçevesinde mantık ağacıyla eşleşen model sütunu bulunamadı.")
    w = {k: v / s for k, v in w.items()}
    out = df.copy()
    if len(df) == 0:
        for k in w:
            out[f"{k}_p16"] = np.empty(0, dtype=float)
            out[f"{k}_p84"] = np.empty(0, dtype=float)
        for col in ("lt_mean", "lt_sd", "lt_p16", "lt_p50", "lt_p84"):
            out[col] = np.empty(0, dtype=float)
        for lev in levels:
            out[f"p_ge_{lev}"] = np.empty(0, dtype=float)
        out.attrs.update(df.attrs)
        out.attrs["logic_tree_weights"] = w
        return out
    for k in w:
        p16, p84 = normal_quantiles(df[k], df[f"{k}_sd"], (Q16, Q84))
        out[f"{k}_p16"], out[f"{k}_p84"] = p16, p84
    keys = list(w.keys())
    mus = [df[k].to_numpy(float) for k in keys]
    sds = [df[f"{k}_sd"].to_numpy(float) for k in keys]
    ws = [w[k] for k in keys]
    _, _, _, W, has_valid, M_safe, S_safe = _prepare_mixture(mus, sds, ws)
    raw_mean = np.sum(W * M_safe, axis=0)
    var = np.sum(W * (S_safe**2 + (M_safe - raw_mean) ** 2), axis=0)
    out["lt_mean"] = np.where(has_valid, np.clip(raw_mean, MMI_MIN, MMI_MAX), np.nan)
    out["lt_sd"] = np.where(has_valid, np.sqrt(np.maximum(var, 0.0)), np.nan)
    for q, name in ((Q16, "lt_p16"), (Q50, "lt_p50"), (Q84, "lt_p84")):
        out[name] = mixture_quantile(q, mus, sds, ws, clip=(MMI_MIN, MMI_MAX))
    for lev in levels:
        thresh = float(lev) - 0.5
        p_ge = np.sum(W * norm.sf((thresh - M_safe) / S_safe), axis=0)
        out[f"p_ge_{lev}"] = np.where(has_valid, p_ge, np.nan)
    if np.any(has_valid):
        mean_w = W[:, has_valid].mean(axis=1)
        eff_w = {k: float(wi) for k, wi in zip(keys, mean_w) if wi > 0.0}
    else:
        eff_w = {}
    out.attrs.update(df.attrs)
    out.attrs["logic_tree_weights"] = eff_w
    return out
