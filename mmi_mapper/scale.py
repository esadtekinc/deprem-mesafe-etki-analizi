"""MMI ölçeği: Roma rakamı, Türkçe açıklama ve renk.

Açıklamalar USGS'in MMI ölçeği tanımlarındaki (Wood & Neumann 1931, USGS ShakeMap
lejantı) "Not felt / Weak / Light / Moderate / Strong / Very strong / Severe /
Violent / Extreme" sınıflarının Türkçe karşılıklarıdır.
"""

from __future__ import annotations

import math

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

# (alt sınır, açıklama, harita rengi) — MMI I–X için tek renk kaynağı (ShakeMap lejantına yakın tonlar)
_CLASSES = [
    (1.0, "Hissedilmez", "#ffffff"),  # I    (< 1.5)
    (1.5, "Zayıf", "#bfccff"),        # II   [1.5, 2.5)
    (2.5, "Zayıf", "#a0e6ff"),        # III  [2.5, 3.5)
    (3.5, "Hafif", "#80ffff"),        # IV   [3.5, 4.5)
    (4.5, "Orta", "#7aff93"),         # V    [4.5, 5.5)
    (5.5, "Güçlü", "#ffff00"),        # VI   [5.5, 6.5)
    (6.5, "Çok güçlü", "#ffc800"),    # VII  [6.5, 7.5)
    (7.5, "Şiddetli", "#ff9100"),     # VIII [7.5, 8.5)
    (8.5, "Yıkıcı", "#ff0000"),       # IX   [8.5, 9.5)
    (9.5, "Aşırı", "#c80000"),        # X+   (>= 9.5)
]

# ShakeMap MMI renk skalası (I → X): işaretçi, raster ve lejant için tek kaynak
MMI_COLORS: tuple[str, ...] = tuple(col for _, _, col in _CLASSES)


def _is_invalid(mmi) -> bool:
    if mmi is None or isinstance(mmi, bool):
        return True
    try:
        return not math.isfinite(float(mmi))
    except (TypeError, ValueError):
        return True


def to_roman(mmi: float) -> str:
    """MMI değerini en yakın tam sayıya yuvarlayıp Roma rakamı döndürür."""
    if _is_invalid(mmi):
        return "-"
    i = int(min(max(round(float(mmi)), 1), 12))
    return ROMAN[i - 1]


def describe(mmi: float) -> tuple[str, str]:
    """(açıklama, renk) döndürür."""
    if _is_invalid(mmi):
        return ("Belirsiz", "#cccccc")
    val = float(mmi)
    label, color = _CLASSES[0][1], _CLASSES[0][2]
    for lo, lab, col in _CLASSES:
        if val >= lo:
            label, color = lab, col
    return label, color
