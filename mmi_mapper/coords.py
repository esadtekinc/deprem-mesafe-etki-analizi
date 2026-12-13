"""Koordinat ayrıştırma ve uzaklık yardımcıları."""

from __future__ import annotations

import math
import numbers
import re

import numpy as np

_DMS = re.compile(r"^\s*(\d+)°\s*(\d+)'\s*([\d.]+)\"?\s*([NSEW])\s*$", re.IGNORECASE)

EARTH_RADIUS_KM = 6371.0088  # IUGG ortalama yarıçap


def dms_to_decimal(koordinat: str) -> float:
    """DMS (39°55'29.1\"N) biçimini ondalık dereceye çevirir."""
    eslesen = _DMS.match(koordinat)
    if not eslesen:
        raise ValueError(f"Koordinat formatı hatalı: {koordinat!r}")
    derece, dakika, saniye, yon = eslesen.groups()
    if int(dakika) >= 60 or float(saniye) >= 60.0:
        raise ValueError(f"DMS dakika/saniye 60'tan küçük olmalı: {koordinat!r}")
    ondalik = float(derece) + float(dakika) / 60 + float(saniye) / 3600
    dir_u = yon.upper()
    if (dir_u in ("N", "S") and ondalik > 90.0) or (dir_u in ("E", "W") and ondalik > 180.0):
        raise ValueError(f"DMS koordinat aralık dışında: {koordinat!r}")
    return -ondalik if dir_u in ("S", "W") else ondalik


def parse_coordinate(deger: str | float) -> float:
    """Ondalık sayı ya da DMS metnini kabul eder."""
    if deger is None or isinstance(deger, bool):
        raise ValueError("Koordinat değeri boş olamaz.")
    if isinstance(deger, numbers.Real):
        val = float(deger)
        if not math.isfinite(val):
            raise ValueError(f"Koordinat sonlu bir sayı olmalı: {deger!r}")
        return val
    txt = str(deger).strip()
    if not txt:
        raise ValueError("Koordinat değeri boş olamaz.")
    try:
        val = float(txt.replace(",", "."))
    except ValueError:
        return dms_to_decimal(txt)
    if not math.isfinite(val):
        raise ValueError(f"Koordinat sonlu bir sayı olmalı: {deger!r}")
    return val


def validate_latlon(lat: float, lon: float) -> tuple[float, float]:
    """Enlem [-90, 90] ve boylam [-180, 180] aralıklarını doğrular."""
    if isinstance(lat, bool) or isinstance(lon, bool):
        raise ValueError(f"Geçersiz enlem/boylam: ({lat}, {lon})")
    la, lo = float(lat), float(lon)
    if not (math.isfinite(la) and math.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0):
        raise ValueError(f"Geçersiz enlem/boylam: ({lat}, {lon})")
    return la, lo


def haversine_km(lat1, lon1, lat2, lon2):
    """Küre üzerinde büyük daire uzaklığı (km). Dizi girdilerini destekler."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def hypocentral_km(repi_km, depth_km):
    """Hiposantral uzaklık: sqrt(Repi² + derinlik²)."""
    return np.sqrt(np.asarray(repi_km, float) ** 2 + float(depth_km) ** 2)
