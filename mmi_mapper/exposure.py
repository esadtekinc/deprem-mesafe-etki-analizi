"""Nüfus maruziyeti (USGS PAGER mantığı): şiddet düzeyine göre etkilenen nüfus.

PAGER, nüfusu tahmin edilen MMI sınıflarına (I, II–III, IV, … X+) göre toplar
(Jaiswal & Wald 2010). Burada iki nüfus kaynağı desteklenir:

1. **Nokta nüfus (varsayılan, çevrimdışı):** GeoNames ``cities15000`` kümesi (nüfusu ≥ 15 000 olan yerleşimler),
   ``geonamescache`` paketiyle birlikte gelir. Lisans: CC BY 4.0 (GeoNames). Kırsal nüfusu içermediği için
   PAGER/GHSL değerlerinden **düşüktür**; göreli karşılaştırma içindir.
2. **Nüfus rasteri:** GHSL GHS-POP ya da TÜİK tabanlı bir GeoTIFF (``raster=...``), rasterio ile okunur.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pandas as pd

PAGER_BINS = [("I", -np.inf, 1.5), ("II–III", 1.5, 3.5), ("IV", 3.5, 4.5), ("V", 4.5, 5.5), ("VI", 5.5, 6.5),
              ("VII", 6.5, 7.5), ("VIII", 7.5, 8.5), ("IX", 8.5, 9.5), ("X+", 9.5, np.inf)]
_PLACE_COLS = ["name", "lat", "lon", "population", "countrycode"]


@functools.lru_cache(maxsize=1)
def _cached_geonames() -> pd.DataFrame:
    import geonamescache

    cities = geonamescache.GeonamesCache(min_city_population=15000).get_cities().values()
    rows = [{k: c[k] for k in ("name", "latitude", "longitude", "population", "countrycode")} for c in cities]
    if not rows:
        return pd.DataFrame(columns=_PLACE_COLS)
    df = pd.DataFrame(rows).rename(columns={"latitude": "lat", "longitude": "lon"})
    return df[_PLACE_COLS]


def geonames_points(lat_range, lon_range, min_population=15000) -> pd.DataFrame:
    df = _cached_geonames()
    sel = df.lat.between(*lat_range) & df.lon.between(*lon_range) & (df.population >= min_population)
    return df[sel].reset_index(drop=True).copy()


def raster_points(path, lat_range, lon_range) -> pd.DataFrame:
    """Nüfus rasterindeki hücre merkezlerini EPSG:4326 nokta tablosu olarak döndürür."""
    import rasterio
    from rasterio.errors import WindowError
    from rasterio.windows import Window, from_bounds

    with rasterio.open(path) as src:
        reproj = src.crs is not None and src.crs.to_epsg() != 4326
        if reproj:
            from pyproj import Transformer

            fwd = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            minx, miny, maxx, maxy = fwd.transform_bounds(lon_range[0], lat_range[0], lon_range[1], lat_range[1])
        else:
            minx, miny, maxx, maxy = lon_range[0], lat_range[0], lon_range[1], lat_range[1]
        win = from_bounds(minx, miny, maxx, maxy, src.transform)
        try:
            win = win.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return pd.DataFrame(columns=_PLACE_COLS)
        if win.width <= 0 or win.height <= 0:
            return pd.DataFrame(columns=_PLACE_COLS)
        col_off = max(int(math.floor(win.col_off)), 0)
        row_off = max(int(math.floor(win.row_off)), 0)
        col_end = min(int(math.ceil(win.col_off + win.width)), src.width)
        row_end = min(int(math.ceil(win.row_off + win.height)), src.height)
        if col_end <= col_off or row_end <= row_off:
            return pd.DataFrame(columns=_PLACE_COLS)
        int_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        arr = src.read(1, window=int_win).astype(float)
        tr = src.window_transform(int_win)
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = 0
        arr[~np.isfinite(arr)] = 0
        rows, cols = np.nonzero(arr > 0)
        if len(rows) == 0:
            return pd.DataFrame(columns=_PLACE_COLS)
        xs, ys = rasterio.transform.xy(tr, rows, cols)
        xs_arr, ys_arr = np.asarray(xs, float), np.asarray(ys, float)
        pop = arr[rows, cols]
        if reproj:
            inv = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            xs_arr, ys_arr = inv.transform(xs_arr, ys_arr)
            xs_arr, ys_arr = np.asarray(xs_arr, float), np.asarray(ys_arr, float)
            keep = ((ys_arr >= lat_range[0]) & (ys_arr <= lat_range[1])
                    & (xs_arr >= lon_range[0]) & (xs_arr <= lon_range[1]))
            xs_arr, ys_arr, pop = xs_arr[keep], ys_arr[keep], pop[keep]
    return pd.DataFrame(dict(name="", lat=ys_arr, lon=xs_arr, population=pop, countrycode=""))


def pager_table(mmi_columns: dict[str, np.ndarray], population: np.ndarray) -> pd.DataFrame:
    """Her senaryo (ör. %16/%50/%84) için MMI sınıfına göre toplam nüfus."""
    out = {"MMI": [b[0] for b in PAGER_BINS]}
    for name, mmi in mmi_columns.items():
        mmi = np.asarray(mmi, float)
        out[name] = [float(population[(mmi >= lo) & (mmi < hi)].sum()) for _, lo, hi in PAGER_BINS]
    return pd.DataFrame(out)


def exposure(event, half_width_deg=3.0, raster=None, tree=None, vs30=None, rupture=None):
    """Senaryo için nüfus maruziyeti. (PAGER tablosu, yerleşim bazlı tablo, Rupture) döndürür."""
    from .model import run_scenario
    from .rupture import build_rupture
    from .uncertainty import add_uncertainty

    lat_r = (event.lat - half_width_deg, event.lat + half_width_deg)
    lon_r = (event.lon - half_width_deg * 1.3, event.lon + half_width_deg * 1.3)
    pts = raster_points(raster, lat_r, lon_r) if raster else geonames_points(lat_r, lon_r)
    if pts.empty:
        rup = rupture or build_rupture(event.mag, event.lat, event.lon, event.depth, rake=event.rake)
        places = pd.DataFrame(columns=[*_PLACE_COLS, "rrup", "vs30", "lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"])
        z = np.empty(0, dtype=float)
        table = pager_table({"%16": z, "Medyan": z, "%84": z}, z)
        return table, places, rup
    df, rup = run_scenario(event, pts.lat.to_numpy(), pts.lon.to_numpy(), vs30=vs30, rupture=rupture)
    df = add_uncertainty(df, tree, finite=rup.is_finite)
    places = pd.concat([pts.reset_index(drop=True),
                        df[["rrup", "vs30", "lt_p16", "lt_p50", "lt_p84", "p_ge_7", "p_ge_8"]]], axis=1)
    table = pager_table({"%16": df.lt_p16, "Medyan": df.lt_p50, "%84": df.lt_p84}, pts.population.to_numpy(float))
    return table, places.sort_values("lt_p50", ascending=False).reset_index(drop=True), rup
