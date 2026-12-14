"""Zemin koşulu (Vs30) ataması.

Öncelik sırası:
1. USGS Global Vs30 Mosaic rasteri. Repoda Türkiye ve çevresi için kırpılmış sürüm vardır
   (``data/vs30/vs30_turkey.tif``, 24–46°D, 33–43.5°K, 30 yay saniyesi). Küresel ızgara için:
   ``python scripts/download_data.py vs30`` → ``data/raw/global_vs30.grd``.
   Kaynak: Heath vd. (2020), USGS; topoğrafik eğim vekili Wald & Allen (2007) temellidir.
2. Kullanıcının verdiği istasyon/nokta Vs30 değerleri.
3. Sabit referans değer (varsayılan 760 m/s, NEHRP B/C sınırı) — uyarıyla.
"""

from __future__ import annotations

import functools
import math
import os
import warnings
from pathlib import Path

import numpy as np

from .paths import DATA_DIR, resolve_data_path

_DATA = DATA_DIR
RASTER_CANDIDATES = [
    resolve_data_path("vs30", "vs30_turkey.tif"),
    resolve_data_path("raw", "global_vs30.grd"),
    resolve_data_path("raw", "global_vs30.tif"),
]
_MAX_CACHED_BYTES = 64 * 1024 * 1024


def _default_raster():
    for p in RASTER_CANDIDATES:
        if p.exists():
            return p
    return RASTER_CANDIDATES[0]


DEFAULT_RASTER = _default_raster()
REFERENCE_VS30 = 760.0


@functools.lru_cache(maxsize=2)
def _load_raster_cached(resolved: Path, mtime_ns: int):
    import rasterio

    with rasterio.open(resolved) as src:
        if src.transform.b != 0 or src.transform.d != 0:
            return None
        arr = src.read(1)
        arr.flags.writeable = False
        return arr, ~src.transform, src.nodata


def _index_raster_array(arr: np.ndarray, inv_transform, nodata, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    vals = np.full(lat.shape, np.nan, dtype=float)
    finite = np.isfinite(lat) & np.isfinite(lon)
    if not np.any(finite):
        return vals
    cols_f, rows_f = inv_transform @ (lon[finite], lat[finite])
    rows_f = np.floor(rows_f)
    cols_f = np.floor(cols_f)
    in_bounds = (
        np.isfinite(rows_f) & np.isfinite(cols_f)
        & (rows_f >= 0) & (rows_f < arr.shape[0])
        & (cols_f >= 0) & (cols_f < arr.shape[1])
    )
    if not np.any(in_bounds):
        return vals
    f_idx = np.flatnonzero(finite)[in_bounds]
    sub = arr[rows_f[in_bounds].astype(np.int64), cols_f[in_bounds].astype(np.int64)].astype(float)
    if nodata is not None and not np.isnan(nodata):
        sub[sub == nodata] = np.nan
    sub[(sub <= 0) | ~np.isfinite(sub)] = np.nan
    vals.ravel()[f_idx] = sub
    return vals


def sample_vs30_raster(lat, lon, path: str | os.PathLike = DEFAULT_RASTER) -> np.ndarray:
    """Rasterdan en yakın hücre değerini örnekler (rasterio gerekir)."""
    import rasterio

    lat = np.atleast_1d(np.asarray(lat, float))
    lon = np.atleast_1d(np.asarray(lon, float))
    if lat.size == 0:
        return np.empty(0, dtype=float)
    resolved = Path(path).resolve()
    st = resolved.stat()
    if st.st_size <= _MAX_CACHED_BYTES:
        cached = _load_raster_cached(resolved, st.st_mtime_ns)
        if cached is not None:
            arr, inv_tr, nodata = cached
            return _index_raster_array(arr, inv_tr, nodata, lat, lon)
    with rasterio.open(resolved) as src:
        if src.transform.b == 0 and src.transform.d == 0:
            finite = np.isfinite(lat) & np.isfinite(lon)
            if not np.any(finite):
                return np.full(lat.shape, np.nan, dtype=float)
            from rasterio.errors import WindowError
            from rasterio.windows import Window, from_bounds

            lo_f, la_f = lon[finite], lat[finite]
            px, py = abs(src.transform.a), abs(src.transform.e)
            win = from_bounds(
                float(lo_f.min()) - px, float(la_f.min()) - py,
                float(lo_f.max()) + px, float(la_f.max()) + py,
                src.transform,
            )
            try:
                win = win.intersection(Window(0, 0, src.width, src.height))
            except WindowError:
                return np.full(lat.shape, np.nan, dtype=float)
            col_off = max(int(math.floor(win.col_off)), 0)
            row_off = max(int(math.floor(win.row_off)), 0)
            col_end = min(int(math.ceil(win.col_off + win.width)), src.width)
            row_end = min(int(math.ceil(win.row_off + win.height)), src.height)
            if col_end <= col_off or row_end <= row_off:
                return np.full(lat.shape, np.nan, dtype=float)
            int_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            arr = src.read(1, window=int_win)
            return _index_raster_array(arr, ~src.window_transform(int_win), src.nodata, lat, lon)
        vals = np.array([v[0] for v in src.sample(zip(lon.ravel(), lat.ravel()))], dtype=float).reshape(lat.shape)
        if src.nodata is not None and not np.isnan(src.nodata):
            vals[vals == src.nodata] = np.nan
    vals[(vals <= 0) | ~np.isfinite(vals)] = np.nan
    return vals


def assign_vs30(lat, lon, raster: str | os.PathLike | None = DEFAULT_RASTER, fallback: float = REFERENCE_VS30,
                given=None) -> tuple[np.ndarray, str]:
    """Her noktaya Vs30 atar. (vs30, kaynak etiketi) döndürür."""
    n = np.atleast_1d(lat).size
    if n == 0:
        if given is not None:
            return np.empty(0, dtype=float), "kullanıcı"
        if raster is not None and Path(raster).exists():
            return np.empty(0, dtype=float), "USGS Vs30 rasteri"
        return np.empty(0, dtype=float), f"sabit {fallback:.0f} m/s"
    if given is not None:
        v = np.broadcast_to(np.asarray(given, float), (n,)).copy()
        return v, "kullanıcı"
    if raster is not None and Path(raster).exists():
        try:
            v = sample_vs30_raster(lat, lon, raster)
            missing = np.isnan(v)
            n_missing = int(missing.sum())
            if n_missing == 0:
                return v, "USGS Vs30 rasteri"
            v = np.where(missing, float(fallback), v)
            if n_missing == n:
                warnings.warn(
                    f"Vs30 rasteri kapsamı dışında/geçersiz ({n_missing}/{n} nokta); "
                    f"tüm noktalara {fallback:.0f} m/s fallback atandı.",
                    UserWarning,
                    stacklevel=2,
                )
                return v, f"Varsayılan {fallback:.0f} m/s (raster dışı)"
            warnings.warn(
                f"Vs30 rasteri kapsamı dışında/geçersiz ({n_missing}/{n} nokta); "
                f"eksik noktalara {fallback:.0f} m/s fallback atandı.",
                UserWarning,
                stacklevel=2,
            )
            return v, f"USGS Vs30 rasteri (kısmi {fallback:.0f} m/s fallback)"
        except ImportError:
            warnings.warn("rasterio kurulu değil; sabit Vs30 kullanılıyor.", stacklevel=2)
    warnings.warn(f"Vs30 rasteri bulunamadı ({raster}); tüm noktalara {fallback} m/s atandı.", stacklevel=2)
    return np.full(n, float(fallback)), f"sabit {fallback:.0f} m/s"


def nehrp_class(vs30):
    """NEHRP zemin sınıfı (A–E) — BSSC sınırları: 1500, 760, 360, 180 m/s.

    Sonlu olmayan (NaN/±inf) veya ≤ 0 değerler için ``None`` döndürür.
    """
    v = np.asarray(vs30, dtype=float)
    valid = np.isfinite(v) & (v > 0.0)
    out = np.full(v.shape, None, dtype=object)
    out[valid & (v <= 180.0)] = "E"
    out[valid & (v > 180.0)] = "D"
    out[valid & (v > 360.0)] = "C"
    out[valid & (v > 760.0)] = "B"
    out[valid & (v > 1500.0)] = "A"
    if v.ndim == 0:
        return out.item()
    return out
