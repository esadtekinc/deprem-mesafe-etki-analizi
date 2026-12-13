"""Komut satırı arayüzü.

Etkileşimli:   mmi-mapper            (ya da python -m mmi_mapper)
Argümanlarla:  mmi-mapper --mag 7.8 --lat 37.226 --lon 37.014 --depth 10 \
                   --site 37.5753,36.9228 --site 36.2023,36.1613
Benchmark depremi (data/events.csv; USGS fayı varsa kullanılır):
               mmi-mapper --event us6000jllz --site 37.5753,36.9228
               mmi-mapper --list-events
"""

from __future__ import annotations

import argparse
import math
import sys
import webbrowser

import numpy as np

from . import ml
from .coords import parse_coordinate, validate_latlon
from .model import MODEL_LABELS, Event, run_scenario
from .scale import describe, to_roman
from .uncertainty import add_uncertainty


def _ask_float(prompt: str) -> float:
    return float(input(prompt).replace(",", "."))


def _parse_sites(raw_sites: list[str]) -> list[tuple[float, float]]:
    if not raw_sites:
        raise ValueError("En az bir --site girin (ör. --site 37.5753,36.9228).")
    sites = []
    for s in raw_sites:
        parts = [v.strip() for v in s.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Geçersiz --site biçimi: {s!r} ('enlem,boylam' bekleniyor).")
        sites.append(validate_latlon(parse_coordinate(parts[0]), parse_coordinate(parts[1])))
    return sites


def _interactive_inputs():
    print("\n📘 Episantral uzaklık: yüzeyde episantra olan uzaklık.")
    print("📘 Hiposantral uzaklık: depremin yer altındaki odağına (hiposantr) olan uzaklık.")
    print("📘 Rjb / Rrup: fayın yüzey izdüşümüne / fay yüzeyine en yakın uzaklık (Mw ≥ 6.5'te sonlu fay).\n")
    print("📍 Episantr koordinatları (ondalık 37.226 ya da DMS 37°13'33.6\"N):")
    eq_lat, eq_lon = validate_latlon(parse_coordinate(input("Enlem: ")), parse_coordinate(input("Boylam: ")))
    sites = []
    print("\n👤 Konum(lar) — bitirmek için 'q'.")
    while True:
        s = input("Enlem (veya q): ")
        if s.strip().lower() == "q":
            break
        sites.append(validate_latlon(parse_coordinate(s), parse_coordinate(input("Boylam: "))))
    if not sites:
        raise ValueError("En az bir konum girmelisiniz.")
    depth = _ask_float("\n🌐 Derinlik (km): ")
    mw = _ask_float("🔢 Moment büyüklüğü (Mw): ")
    return Event(mag=mw, lat=eq_lat, lon=eq_lon, depth=depth), sites


def report(df, models=("allen2012_rrup", "bayrak2019", "kale2015_wgrw12", "legacy")) -> None:
    print(f"\nKaynak: {df.attrs.get('rupture_source')} | Vs30: {df.attrs.get('vs30_source')}")
    for i, r in df.reset_index(drop=True).iterrows():
        print(f"\n👤 Konum {i + 1}  ({r.lat:.4f}, {r.lon:.4f})")
        print(f"  Repi {r.repi:.1f} km · Rhyp {r.rhyp:.1f} km · Rjb {r.rjb:.1f} km · Rrup {r.rrup:.1f} km · Vs30 {r.vs30:.0f} m/s")
        for m in models:
            if m not in df:
                continue
            mu, sd = r[m], r.get(f"{m}_sd", np.nan)
            sd_txt = "" if np.isnan(sd) else f" ± {sd:.2f}"
            label = describe(mu)[0] if m != "legacy" else "doğrulanmamış"
            print(f"  {MODEL_LABELS[m]:<34}: {mu:5.2f}{sd_txt}  → {to_roman(mu)} ({label})")
        if "lt_p50" in df:
            print(f"  {'Mantık ağacı %16 / %50 / %84':<34}: {r.lt_p16:.2f} / {r.lt_p50:.2f} / {r.lt_p84:.2f}"
                  f"  → {to_roman(r.lt_p50)} ({describe(r.lt_p50)[0]})")
            print(f"  {'P(MMI ≥ VII) · P(MMI ≥ VIII)':<34}: {r.p_ge_7:.0%} · {r.p_ge_8:.0%}")
        if "hybrid_ml" in df:
            print(f"  {'Hibrit ML (Kale2015 + LightGBM)':<34}: {r.hybrid_ml:5.2f}"
                  f"  → {to_roman(r.hybrid_ml)} ({describe(r.hybrid_ml)[0]})")


def run(event: Event, sites, vs30=None, html="deprem_haritasi.html", open_browser=True, rupture_geojson=None,
        include_ml: bool = False):
    lat = [s[0] for s in sites]
    lon = [s[1] for s in sites]
    df, rup = run_scenario(event, lat, lon, vs30=vs30, rupture_geojson=rupture_geojson)
    df = add_uncertainty(df, finite=rup.is_finite)
    if include_ml:
        hyb = ml.predict_scenario_ml(df, event.mag, event.depth)
        if hyb is not None:
            df["hybrid_ml"] = hyb
    report(df)
    if html:
        from .mapping import scenario_map

        scenario_map(event, df, rup).save(html)
        print(f"\n🗺️  Harita kaydedildi: {html}")
        if open_browser:
            webbrowser.open(html)
    return df, rup


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="MMI Intensity Mapper")
    p.add_argument("--event", default=None, help="data/events.csv'deki USGS olay kimliği (ör. us6000jllz)")
    p.add_argument("--list-events", action="store_true", help="hazır depremleri listele ve çık")
    p.add_argument("--mag", type=float)
    p.add_argument("--lat")
    p.add_argument("--lon")
    p.add_argument("--depth", type=float, default=10.0)
    p.add_argument("--rake", type=float, default=None)
    p.add_argument("--site", action="append", default=[], help="enlem,boylam (tekrarlanabilir)")
    p.add_argument("--vs30", type=float, default=None, help="tüm noktalar için sabit Vs30 (m/s)")
    p.add_argument("--rupture", default=None, help="3B fay GeoJSON'u (USGS FFM / ShakeMap rupture.json)")
    p.add_argument("--include-ml", action="store_true", help="varsa eğitilmiş LightGBM hibrit artık modelini ekle")
    p.add_argument("--html", default="deprem_haritasi.html")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args(argv)
    if a.list_events:
        from .events import load_events

        for eid, r in load_events().iterrows():
            print(f"{eid:<12} Mw {r.mag:.1f}  {r['name']:<32} fay: {r.rupture}")
        return
    try:
        if a.vs30 is not None and (not math.isfinite(a.vs30) or a.vs30 <= 0):
            raise ValueError("--vs30 pozitif ve sonlu bir sayı olmalıdır.")
        if a.rake is not None and not math.isfinite(a.rake):
            raise ValueError("--rake sonlu bir sayı olmalıdır.")
        if a.event is not None:
            from .events import get_event, load_events, rupture_file

            evs = load_events()
            if a.event not in evs.index:
                raise ValueError(f"Bilinmeyen olay: {a.event} (liste için --list-events)")
            event = get_event(a.event, evs)
            if a.rupture is None and rupture_file(a.event, evs) is not None:
                a.rupture = str(rupture_file(a.event, evs))
            sites = _parse_sites(a.site)
        elif a.mag is not None:
            if a.lat is None or a.lon is None:
                raise ValueError("--mag ile birlikte --lat ve --lon zorunludur.")
            if not (math.isfinite(a.mag) and 0.0 < a.mag <= 10.0):
                raise ValueError("Moment büyüklüğü (Mw) (0, 10] aralığında olmalı.")
            if not (math.isfinite(a.depth) and 0.0 <= a.depth <= 700.0):
                raise ValueError("Derinlik [0, 700] km aralığında olmalı.")
            eq_lat, eq_lon = validate_latlon(parse_coordinate(a.lat), parse_coordinate(a.lon))
            event = Event(mag=a.mag, lat=eq_lat, lon=eq_lon, depth=a.depth, rake=a.rake)
            sites = _parse_sites(a.site)
        elif a.lat is not None or a.lon is not None or a.site:
            raise ValueError("Komut satırı modunda --mag veya --event belirtilmelidir.")
        else:
            event, sites = _interactive_inputs()
        run(event, sites, vs30=a.vs30, html=a.html, open_browser=not a.no_browser,
            rupture_geojson=a.rupture, include_ml=a.include_ml)
    except ValueError as e:
        print(f"⚠️ Hata: {e}", file=sys.stderr)
        raise SystemExit(2) from e


if __name__ == "__main__":
    main()
