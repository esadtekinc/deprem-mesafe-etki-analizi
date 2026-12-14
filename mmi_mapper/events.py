"""Benchmark depremleri: olay tablosu, fay geometrisi ve gözlemler.

Benchmark betiği, Streamlit arayüzü ve not defteri aynı seçimleri bu modülden alır:

* ``data/events.csv``: altı büyük depremin USGS ComCat parametreleri ve seçilen fay
  (ShakeMap → FFM → otomatik GEM).
* ``data/observations/usgs_observations.csv``: DYFI, ShakeMap istasyonları (AFAD, KOERI vd.)
  ve makrosismik saha şiddetleri.
* ``data/raw/<event_id>/afad_stations.csv`` ve ``field_map.csv`` varsa gözlemlere eklenir.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd

from . import observations as O
from .model import Event
from .paths import REPO_ROOT, resolve_data_path, resolve_repo_path
from .rupture import Rupture, build_rupture

ROOT = REPO_ROOT
EVENTS_CSV = resolve_data_path("events.csv")
USGS_OBS = resolve_data_path("observations", "usgs_observations.csv")
RAW = resolve_data_path("raw")

GEOMETRIES = {
    "auto": "USGS fayı (ShakeMap / FFM), yoksa otomatik GEM",
    "gem": "Otomatik GEM izi + Thingbaijam 2017",
    "point": "Nokta kaynak",
}


@functools.lru_cache(maxsize=4)
def _read_csv_cached(resolved: Path, mtime_ns: int, index_col: str | None) -> pd.DataFrame:
    df = pd.read_csv(resolved, encoding="utf-8")
    return df.set_index(index_col) if index_col else df


def load_events(path=EVENTS_CSV) -> pd.DataFrame:
    """Olay tablosu, ``event_id`` dizinli."""
    resolved = Path(path).resolve()
    return _read_csv_cached(resolved, resolved.stat().st_mtime_ns, "event_id").copy()


def get_event(event_id: str, events: pd.DataFrame | None = None) -> Event:
    e = (load_events() if events is None else events).loc[event_id]
    return Event(mag=float(e.mag), lat=float(e.lat), lon=float(e.lon), depth=float(e.depth_km), event_id=event_id)


def rupture_file(event_id: str, events: pd.DataFrame | None = None) -> Path | None:
    """Olay için repodaki USGS fay dosyası (yoksa ``None``)."""
    e = (load_events() if events is None else events).loc[event_id]
    f = e.get("rupture_file")
    return resolve_repo_path(f, repo_root=ROOT) if isinstance(f, str) and f else None


def event_rupture(event_id: str, geometry: str = "auto", events: pd.DataFrame | None = None) -> Rupture:
    """``geometry``: 'auto' (data/events.csv'deki seçim), 'gem' (GEM + Thingbaijam) ya da 'point'."""
    if geometry not in GEOMETRIES:
        raise ValueError(f"Bilinmeyen geometri: {geometry!r} (seçenekler: {', '.join(GEOMETRIES)})")
    evs = load_events() if events is None else events
    ev = get_event(event_id, evs)
    if geometry == "point":
        return build_rupture(ev.mag, ev.lat, ev.lon, ev.depth, use_finite=False)
    f = rupture_file(event_id, evs)
    if geometry == "gem" or f is None:
        return build_rupture(ev.mag, ev.lat, ev.lon, ev.depth)
    return build_rupture(ev.mag, ev.lat, ev.lon, ev.depth, rupture_geojson=f)


def usgs_observations(event_id: str, path=USGS_OBS, raw_dir=RAW) -> pd.DataFrame:
    """Olayın tüm gözlemleri: repodaki USGS tablosu + varsa elle eklenen AFAD ve saha dosyaları."""
    resolved = Path(path).resolve()
    u = _read_csv_cached(resolved, resolved.stat().st_mtime_ns, None)
    parts = [u[u.event_id == event_id].drop(columns=["event_id"])]
    folder = Path(raw_dir) / event_id
    if (folder / "afad_stations.csv").exists():
        parts.append(O.load_afad_csv(folder / "afad_stations.csv"))
    if (folder / "field_map.csv").exists():
        parts.append(O.load_field_map(folder / "field_map.csv"))
    return O.add_quality_flags(pd.concat(parts, ignore_index=True), dataset="usgs", event_id=event_id)
