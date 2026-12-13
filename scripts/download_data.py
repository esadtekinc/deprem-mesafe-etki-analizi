"""Doğrulama ve zemin verilerini indirir (USGS ComCat ürünleri, Vs30 rasteri).

Kullanım
--------
    python scripts/download_data.py usgs us6000jllz          # DYFI, ShakeMap istasyonları, rupture.json, FFM
    python scripts/download_data.py vs30                     # USGS Global Vs30 Mosaic (~610 MB)

USGS ürün dosya adları sürümden sürüme değişebildiği için, ComCat olay detayındaki
ürün içeriği (contents) son ekine göre aranır. Dosyalar ``data/raw/<event_id>/`` altına yazılır.

AFAD TADAS istasyon verisi otomatik indirilemez (oturum gerektirir). https://tadas.afad.gov.tr
adresinden indirilen istasyon tablosunu ``data/raw/<event_id>/afad_stations.csv`` olarak kaydedin;
beklenen sütunlar: station, lat, lon, pgv_cms (ve varsa vs30, rjb_km).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
VS30_URL = "https://apps.usgs.gov/shakemap_geodata/vs30/global_vs30.grd"  # https://earthquake.usgs.gov/data/vs30/
COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={eid}&format=geojson"
ALLOWED_HOSTS = {"earthquake.usgs.gov", "apps.usgs.gov"}
_EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,40}$")
WANTED = {
    "dyfi": ["cdi_geo_1km.txt", "cdi_geo.txt", "cdi_zip.txt"],
    "shakemap": ["stationlist.json", "rupture.json"],
    "finite-fault": ["FFM.geojson"],
}


def validate_event_id(event_id: str) -> str:
    if not isinstance(event_id, str) or not _EVENT_ID_RE.fullmatch(event_id):
        raise ValueError(f"Geçersiz USGS olay kimliği: {event_id!r}")
    return event_id


def validate_https_url(url: str, allowed_hosts=ALLOWED_HOSTS) -> str:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or (host not in allowed_hosts and not host.endswith(".usgs.gov")):
        raise ValueError(f"Güvenli olmayan veya izin verilmeyen URL: {url!r}")
    return url


def _get(url: str) -> bytes:
    validate_https_url(url)
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (doğrulanmış USGS HTTPS adresi)
        return r.read()


def download_usgs(event_id: str) -> list[Path]:
    validate_event_id(event_id)
    out_dir = (RAW / event_id).resolve()
    if not out_dir.is_relative_to(RAW.resolve()):
        raise ValueError(f"Geçersiz hedef dizin: {event_id!r}")
    detail = json.loads(_get(COMCAT.format(eid=event_id)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "detail.json").write_text(json.dumps(detail), encoding="utf-8")
    saved = []
    products = detail["properties"].get("products", {})
    for ptype, suffixes in WANTED.items():
        if ptype not in products:
            print(f"  - {ptype}: ürün yok")
            continue
        contents = products[ptype][0]["contents"]
        for suf in suffixes:
            keys = [k for k in contents if k.endswith(suf)]
            if not keys:
                continue
            target = out_dir / f"{ptype}_{suf}"
            target.write_bytes(_get(contents[keys[0]]["url"]))
            saved.append(target)
            print(f"  ✓ {target.relative_to(RAW.parent.parent)}")
    return saved


def download_vs30(url: str) -> Path:
    validate_https_url(url)
    RAW.mkdir(parents=True, exist_ok=True)
    name = Path(urllib.parse.urlparse(url).path).name or "global_vs30.grd"
    target = (RAW / name).resolve()
    if not target.is_relative_to(RAW.resolve()):
        raise ValueError(f"Geçersiz dosya adı: {name!r}")
    print(f"İndiriliyor: {url}")
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:  # noqa: S310
            shutil.copyfileobj(resp, out)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("usgs")
    u.add_argument("event_id")
    v = sub.add_parser("vs30")
    v.add_argument("--url", default=VS30_URL,
                   help="USGS Global Vs30 Mosaic ızgarası (varsayılan: %(default)s, ~610 MB)")
    a = p.parse_args(argv)
    try:
        if a.cmd == "usgs":
            download_usgs(a.event_id)
        else:
            download_vs30(a.url)
    except ValueError as e:
        sys.exit(f"Geçersiz girdi: {e}")
    except OSError as e:
        sys.exit(f"İndirme başarısız: {e}")


if __name__ == "__main__":
    main()
