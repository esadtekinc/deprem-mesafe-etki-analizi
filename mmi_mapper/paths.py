"""Merkezi yol çözümleyici: repo kökü, hafif veri, sonuçlar ve opsiyonel ``data_drive/``.

Repo içi hafif dosyalar (``data/``, ``results/``) CI ve temiz klonlarda her zaman çalışır.
Büyük rasterler, harici ham veriler ve ağır harita/grafik çıktıları için kalıcı Drive
dizini (``MMI_MAPPER_DATA_DRIVE`` ortam değişkeni veya ``<REPO_ROOT>/data_drive``)
mevcutsa öncelikli olarak kullanılır; yoksa hafif repo yollarına düşülür.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_DIR: Path = REPO_ROOT / "results"
DATA_DRIVE_ENV: str = "MMI_MAPPER_DATA_DRIVE"

_UNSET = object()


def get_data_drive_dir(repo_root: str | os.PathLike = REPO_ROOT) -> Path | None:
    """Opsiyonel kalıcı Drive dizinini döndürür; tanımlı veya mevcut değilse ``None``."""
    env = os.environ.get(DATA_DRIVE_ENV)
    if env is not None:
        stripped = env.strip()
        if not stripped:
            return None
        cand = Path(stripped).expanduser()
        return cand if cand.is_dir() else None
    cand = Path(repo_root) / "data_drive"
    return cand if cand.is_dir() else None


DATA_DRIVE_DIR: Path | None = get_data_drive_dir()


def _active_data_drive(data_drive=_UNSET) -> Path | None:
    if data_drive is not _UNSET:
        if data_drive is None:
            return None
        cand = Path(data_drive).expanduser()
        return cand if cand.is_dir() else None
    if DATA_DRIVE_ENV in os.environ:
        return get_data_drive_dir()
    if DATA_DRIVE_DIR is not None:
        cand = Path(DATA_DRIVE_DIR)
        return cand if cand.is_dir() else None
    return None


def resolve_data_path(
    *parts: str | os.PathLike,
    prefer_drive: bool = True,
    data_drive=_UNSET,
    data_dir: str | os.PathLike = DATA_DIR,
) -> Path:
    """Veri/raster yolunu çözer: ``data_drive/`` içinde varsa orayı, yoksa ``data/`` yolunu döner."""
    if not parts:
        drive = _active_data_drive(data_drive) if prefer_drive else None
        return drive if drive is not None else Path(data_dir)
    rel = Path(*parts)
    if rel.is_absolute():
        return rel
    if prefer_drive:
        drive = _active_data_drive(data_drive)
        if drive is not None:
            for cand in (drive / rel, drive / "data" / rel):
                if cand.exists():
                    return cand
    return Path(data_dir) / rel


def resolve_output_dir(
    *parts: str | os.PathLike,
    prefer_drive: bool = True,
    data_drive=_UNSET,
    results_dir: str | os.PathLike = RESULTS_DIR,
    create: bool = False,
) -> Path:
    """Ağır çıktı dizinini çözer: ``data_drive/`` mevcutsa ``data_drive/outputs/...``, yoksa ``results/...``."""
    rel = Path(*parts) if parts else None
    if rel is not None and rel.is_absolute():
        out = rel
    else:
        drive = _active_data_drive(data_drive) if prefer_drive else None
        if drive is not None:
            if rel is None or not rel.parts:
                out = drive / "outputs"
            elif rel.parts[0] == "outputs":
                out = drive / rel
            else:
                out = drive / "outputs" / rel
        else:
            out = Path(results_dir) / rel if (rel is not None and rel.parts) else Path(results_dir)
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def resolve_repo_path(
    path: str | os.PathLike,
    *,
    prefer_drive: bool = True,
    data_drive=_UNSET,
    repo_root: str | os.PathLike = REPO_ROOT,
) -> Path:
    """Repo köküne göreli bir yolu çözer; ``data/...`` yollarında önce ``data_drive/`` aranır."""
    norm = Path(str(path).replace("\\", "/"))
    if norm.is_absolute():
        return norm
    if norm.parts and norm.parts[0] == "data" and len(norm.parts) > 1:
        return resolve_data_path(
            *norm.parts[1:],
            prefer_drive=prefer_drive,
            data_drive=data_drive,
            data_dir=Path(repo_root) / "data",
        )
    return Path(repo_root) / norm
