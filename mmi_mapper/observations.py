"""Gözlem yükleyicileri. Hepsi ortak bir tablo döndürür:

    lat, lon, obs_mmi, obs_type, source  (+ varsa pgv_cms, vs30, station, n_resp)

* Enstrümantal (PGV → MMI): KOERI tablosu, ShakeMap stationlist.json, AFAD CSV.
  ``obs_mmi`` varsayılan olarak Worden vd. (2012) ile hesaplanır (ShakeMap uygulaması);
  ``obs_mmi_ba14`` sütunu Bilal & Askan (2014) karşılığını da tutar.
* Makrosismik: USGS DYFI (cdi_geo / cdi_zip), saha haritası CSV'si (lat, lon, mmi).
"""

from __future__ import annotations

import json
import math
import numbers
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .gmice import bilal_askan2014_pgv, wgrw12_pgv
from .paths import DATA_DIR, resolve_data_path

DATA = DATA_DIR
KOERI = resolve_data_path("observations", "koeri_strong_motion.csv")
KOERI_MAX_CRUSTAL_DEPTH_KM = 80.0
KOERI_MIN_SNR_DB = 0.0
DUZCE_EVENT_ID = "usp0009hev"


def add_quality_flags(
    df: pd.DataFrame,
    *,
    dataset: str | None = None,
    event_id: str | None = None,
    max_depth_km: float = KOERI_MAX_CRUSTAL_DEPTH_KM,
    min_snr_db: float = KOERI_MIN_SNR_DB,
) -> pd.DataFrame:
    """Ham satırları silmeden deterministik veri kalite bayrakları ekler.

    * KOERI (``dataset="koeri"`` veya ``ev_depth_km``/``snr_db`` sütunları varsa):
      ``is_crustal`` (``ev_depth_km <= 80.0``), ``snr_ok`` (``snr_db`` ``NaN`` ise ``True``,
      sayısal ise ``snr_db >= 0.0``), ``qc_pass`` (``is_crustal & snr_ok``) ve ``qc_reason``.
    * USGS 6-deprem (``dataset="usgs"``): Düzce 1999 (``usp0009hev``) içindeki ``DAPHNE``
      ağı/kaynağı satırları ``qc_pass = False``, ``qc_reason = "duzce_daphne_anomaly"`` ile
      işaretlenir; diğer geçerli satırlar ``qc_pass = True``, ``qc_reason = "ok"`` kalır.
    """
    out = df.copy()
    n = len(out)
    kind = dataset
    if kind is None:
        kind = "koeri" if ({"ev_depth_km", "snr_db"} & set(out.columns)) else "usgs"

    if kind == "koeri":
        if n == 0:
            out["is_crustal"] = pd.Series(dtype=bool)
            out["snr_ok"] = pd.Series(dtype=bool)
            out["qc_pass"] = pd.Series(dtype=bool)
            out["qc_reason"] = pd.Series(dtype=object)
            return out
        if "ev_depth_km" in out.columns:
            depth = pd.to_numeric(out["ev_depth_km"], errors="coerce")
            is_crustal = (np.isfinite(depth) & (depth <= float(max_depth_km))).to_numpy(dtype=bool)
        else:
            is_crustal = np.ones(n, dtype=bool)
        if "snr_db" in out.columns:
            snr = pd.to_numeric(out["snr_db"], errors="coerce")
            snr_ok = (snr.isna() | (np.isfinite(snr) & (snr >= float(min_snr_db)))).to_numpy(dtype=bool)
        else:
            snr_ok = np.ones(n, dtype=bool)
        qc_pass = is_crustal & snr_ok
        reasons: list[str] = []
        for cr, sn in zip(is_crustal, snr_ok):
            parts = []
            if not cr:
                parts.append("non_crustal_depth")
            if not sn:
                parts.append("negative_snr")
            reasons.append(";".join(parts) if parts else "ok")
        out["is_crustal"] = is_crustal
        out["snr_ok"] = snr_ok
        out["qc_pass"] = qc_pass
        out["qc_reason"] = reasons
        return out

    if n == 0:
        out["qc_pass"] = pd.Series(dtype=bool)
        out["qc_reason"] = pd.Series(dtype=object)
        return out

    if "event_id" in out.columns:
        ev_series = out["event_id"]
        if event_id is not None:
            ev_series = ev_series.fillna(event_id)
        is_duzce = ev_series.fillna("").astype(str).eq(DUZCE_EVENT_ID).to_numpy(dtype=bool)
    elif event_id is not None:
        is_duzce = np.full(n, str(event_id) == DUZCE_EVENT_ID, dtype=bool)
    else:
        is_duzce = np.zeros(n, dtype=bool)

    net_match = (
        out["network"].fillna("").astype(str).str.upper().str.contains("DAPHNE", regex=False).to_numpy(dtype=bool)
        if "network" in out.columns
        else np.zeros(n, dtype=bool)
    )
    src_match = (
        out["source"].fillna("").astype(str).str.upper().str.contains("DAPHNE", regex=False).to_numpy(dtype=bool)
        if "source" in out.columns
        else np.zeros(n, dtype=bool)
    )
    duzce_daphne = is_duzce & (net_match | src_match)
    out["qc_pass"] = ~duzce_daphne
    out["qc_reason"] = np.where(duzce_daphne, "duzce_daphne_anomaly", "ok")
    return out


def _instrumental(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["obs_mmi"] = wgrw12_pgv(df["pgv_cms"].to_numpy(float))[0]
    df["obs_mmi_ba14"] = bilal_askan2014_pgv(df["pgv_cms"].to_numpy(float))[0]
    df["obs_type"] = "enstrümantal"
    return df


def load_koeri(path=KOERI, event_id: str | None = None, min_mw: float | None = None) -> pd.DataFrame:
    """KOERI kuvvetli yer hareketi kayıtları (bkz. data/observations/README.md)."""
    d = pd.read_csv(path, encoding="utf-8")
    if event_id is not None:
        d = d[d.event_id == event_id]
    if min_mw is not None:
        d = d[d.mw >= min_mw]
    d = d.rename(columns={"sta_lat": "lat", "sta_lon": "lon"})
    d["source"] = "KOERI"
    return add_quality_flags(_instrumental(d), dataset="koeri")


def _find(cols, *patterns):
    for p in patterns:
        for c in cols:
            if re.fullmatch(p, c.strip(), flags=re.IGNORECASE):
                return c
    return None


def load_dyfi(path, min_responses: int = 3) -> pd.DataFrame:
    """USGS DYFI geokodlu/ilçe tablosu (cdi_geo.txt, cdi_geo_1km.txt, cdi_zip.txt).

    Biçim: ``# Columns: Geocoded box,CDI,No. of responses,Hypocentral distance,Latitude,Longitude,Suspect?,...``
    başlık satırı ve tırnaklı CSV satırları. Şüpheli (Suspect? = 1) hücreler atılır; en az ``min_responses``
    yanıtlı hücreler tutulur.
    """
    import csv

    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header = None
    rows = []
    for line in lines:
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            body = body.split(":", 1)[1] if body.lower().startswith("columns:") else body
            cand = [c.strip().rstrip("[").strip() for c in body.replace("[,", ",").replace("]", "").split(",")]
            if any(re.fullmatch("cdi|mmi", c, re.I) for c in cand):
                header = cand
            continue
        if line.strip():
            rows.append(next(csv.reader([line])))
    if header is None:
        df = pd.read_csv(path)
    else:
        n = len(header)
        df = pd.DataFrame([r[:n] + [""] * (n - len(r)) for r in rows], columns=header)
    cols = list(df.columns)
    c_cdi = _find(cols, r"cdi", r"mmi", r"intensity")
    c_lat = _find(cols, r"lat(itude)?")
    c_lon = _find(cols, r"lon(gitude)?")
    c_n = _find(cols, r"(no\.? of )?responses?", r"nresp", r"n_resp", r"numresp")
    c_sus = _find(cols, r"suspect\??")
    c_dist = _find(cols, r"hypocentral distance")
    if None in (c_cdi, c_lat, c_lon):
        raise ValueError(f"DYFI dosyasında CDI/enlem/boylam sütunları bulunamadı: {cols}")
    out = pd.DataFrame({"lat": pd.to_numeric(df[c_lat], errors="coerce"),
                        "lon": pd.to_numeric(df[c_lon], errors="coerce"),
                        "obs_mmi": pd.to_numeric(df[c_cdi], errors="coerce")})
    if c_dist is not None:
        out["dyfi_rhyp_km"] = pd.to_numeric(df[c_dist], errors="coerce")
    if c_sus is not None:
        out = out[pd.to_numeric(df[c_sus], errors="coerce").fillna(0).to_numpy() == 0]
    if c_n is not None:
        out["n_resp"] = pd.to_numeric(df.loc[out.index, c_n], errors="coerce")
        out = out[out.n_resp >= min_responses]
    out = out.dropna(subset=["lat", "lon", "obs_mmi"])
    out["obs_type"], out["source"] = "DYFI", "USGS DYFI"
    return out.reset_index(drop=True)


def load_shakemap_stations(path, networks: tuple[str, ...] | None = None) -> pd.DataFrame:
    """ShakeMap stationlist.json içindeki sismik istasyonların PGV değerleri (cm/s).

    PGV, özellikteki ``pgv`` alanından ya da kanal genliklerinin (``channels[].amplitudes[]``,
    name == 'pgv') en büyüğünden okunur. ``networks`` verilirse yalnızca o ağlar tutulur
    (ör. AFAD için ('TK',)).
    """
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for f in gj.get("features", []):
        p = f.get("properties", {})
        # ShakeMap istasyon listesi DYFI hücrelerini de "macroseismic" olarak içerir; yalnızca sismik istasyonlar
        if str(p.get("station_type", "seismic")).lower() != "seismic":
            continue
        flags = [str(a.get("flag", "0")) for ch in p.get("channels", []) for a in ch.get("amplitudes", [])
                 if str(a.get("name", "")).lower() == "pgv" and not str(ch.get("name", "")).upper().endswith("Z")]
        if flags and all(f != "0" for f in flags):
            continue  # ShakeMap'in aykırı (Outlier) olarak işaretlediği istasyonlar
        net = str(p.get("network", p.get("source", "")))
        if networks and net not in networks:
            continue
        pgv = p.get("pgv")
        if not (isinstance(pgv, numbers.Real) and not isinstance(pgv, bool) and math.isfinite(float(pgv))):
            vals = [float(a["value"]) for ch in p.get("channels", []) for a in ch.get("amplitudes", [])
                    if str(a.get("name", "")).lower() == "pgv"
                    and isinstance(a.get("value"), numbers.Real) and not isinstance(a.get("value"), bool)
                    and math.isfinite(float(a["value"]))
                    and str(a.get("flag", "0")) == "0" and not str(ch.get("name", "")).upper().endswith("Z")]
            pgv = max(vals) if vals else None
        if pgv is None or not math.isfinite(float(pgv)) or float(pgv) <= 0:
            continue
        coords = (f.get("geometry") or {}).get("coordinates")
        if not coords or len(coords) < 2:
            continue
        lon, lat = coords[:2]
        vs30 = p.get("vs30")
        valid_vs30 = isinstance(vs30, numbers.Real) and not isinstance(vs30, bool) and math.isfinite(float(vs30))
        rows.append(dict(station=p.get("code", p.get("id")), network=net, lat=lat, lon=lon, pgv_cms=float(pgv),
                         vs30=float(vs30) if valid_vs30 else np.nan))
    if not rows:
        return pd.DataFrame(columns=["station", "network", "lat", "lon", "pgv_cms", "vs30",
                                     "source", "obs_mmi", "obs_mmi_ba14", "obs_type"])
    df = pd.DataFrame(rows)
    df["source"] = "ShakeMap istasyon"
    return _instrumental(df)


def load_afad_csv(path) -> pd.DataFrame:
    """Elle indirilen AFAD TADAS istasyon tablosu: station, lat, lon, pgv_cms [, vs30]."""
    df = pd.read_csv(path)
    missing = {"lat", "lon", "pgv_cms"} - set(df.columns)
    if missing:
        raise ValueError(f"AFAD tablosunda eksik sütunlar: {missing}")
    df["source"] = "AFAD"
    return _instrumental(df)


def load_field_map(path, scale: str = "MMI") -> pd.DataFrame:
    """Saha araştırması şiddet noktaları (ör. Albayrak vd. 2024 sayısallaştırması): lat, lon, mmi."""
    df = pd.read_csv(path)
    c = _find(list(df.columns), r"mmi", r"intensity", r"ems98?", r"i")
    missing = {"lat", "lon"} - set(df.columns)
    if missing or c is None:
        raise ValueError(f"Saha haritası CSV'sinde lat/lon veya şiddet sütunu bulunamadı: {list(df.columns)}")
    out = pd.DataFrame({"lat": df["lat"], "lon": df["lon"], "obs_mmi": pd.to_numeric(df[c], errors="coerce")})
    out["obs_type"], out["source"] = "saha", f"saha haritası ({scale})"
    return out.dropna()


def vs30_from_stationlist(df: pd.DataFrame, path, max_km: float = 7.0) -> pd.DataFrame:
    """Vs30'u eksik noktalara, ShakeMap stationlist.json'daki en yakın noktanın Vs30 değerini atar.

    ShakeMap, istasyon listesindeki her noktaya (sismik istasyon ve DYFI hücresi) USGS Global Vs30 ızgarasından
    değer atar. USGS rasteri indirilemediğinde bu değerler ``max_km`` içindeki en yakın komşu ile kullanılır.
    """
    from .coords import haversine_km

    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    pts_list = []
    for f in gj.get("features", []):
        props = f.get("properties") or {}
        coords = (f.get("geometry") or {}).get("coordinates")
        if coords and len(coords) >= 2 and isinstance(props.get("vs30"), (int, float)):
            pts_list.append((coords[1], coords[0], props["vs30"]))
    pts = np.array(pts_list, dtype=float) if pts_list else np.empty((0, 3), dtype=float)
    df = df.copy()
    if "vs30" not in df:
        df["vs30"] = np.nan
    df["vs30_source"] = np.where(df["vs30"].notna(), "gözlem", "")
    if len(pts) == 0:
        return df
    na_idx = np.where(df["vs30"].isna())[0]
    if na_idx.size == 0:
        return df
    vs_col = df.columns.get_loc("vs30")
    src_col = df.columns.get_loc("vs30_source")
    lat_arr = df["lat"].to_numpy(float)
    lon_arr = df["lon"].to_numpy(float)
    for start in range(0, len(na_idx), 500):
        chunk = na_idx[start:start + 500]
        d = haversine_km(lat_arr[chunk, None], lon_arr[chunk, None], pts[None, :, 0], pts[None, :, 1])
        j = np.argmin(d, axis=1)
        min_d = d[np.arange(len(chunk)), j]
        matched = min_d <= max_km
        if np.any(matched):
            hit_rows = chunk[matched]
            df.iloc[hit_rows, vs_col] = pts[j[matched], 2]
            df.iloc[hit_rows, src_col] = "ShakeMap (en yakın komşu)"
    return df
