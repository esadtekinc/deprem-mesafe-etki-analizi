"""Merkezi yol çözümleyici (paths.py), veri kalite bayrakları (QC), uzak-alan DIST_BINS ve uyarı hijyeni testleri."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmi_mapper import benchmark as B
from mmi_mapper import events as E
from mmi_mapper import ml
from mmi_mapper import observations as O
from mmi_mapper import paths as P
from mmi_mapper import rupture, site


def test_paths_data_drive_present_and_fallback(tmp_path, monkeypatch):
    fake_repo = tmp_path / "repo"
    local_data = fake_repo / "data"
    local_results = fake_repo / "results"
    (local_data / "vs30").mkdir(parents=True)
    (local_data / "faults").mkdir(parents=True)
    (local_data / "vs30" / "vs30_turkey.tif").write_bytes(b"local")
    (local_data / "faults" / "only_local.geojson").write_text("{}", encoding="utf-8")

    # 1) data_drive yokken temiz geri-düşüş (CI / temiz klon)
    monkeypatch.delenv(P.DATA_DRIVE_ENV, raising=False)
    monkeypatch.setattr(P, "DATA_DRIVE_DIR", None)
    assert P.get_data_drive_dir(repo_root=fake_repo) is None
    assert P.resolve_data_path("vs30", "vs30_turkey.tif", data_dir=local_data) == local_data / "vs30" / "vs30_turkey.tif"
    assert P.resolve_output_dir(results_dir=local_results) == local_results
    assert P.resolve_output_dir("benchmark", results_dir=local_results) == local_results / "benchmark"

    # 2) <REPO_ROOT>/data_drive mevcutsa önce orası seçilir, eksik dosya local data/'ya düşer
    repo_drive = fake_repo / "data_drive"
    (repo_drive / "vs30").mkdir(parents=True)
    (repo_drive / "vs30" / "vs30_turkey.tif").write_bytes(b"drive")
    assert P.get_data_drive_dir(repo_root=fake_repo) == repo_drive

    assert (
        P.resolve_data_path("vs30", "vs30_turkey.tif", data_drive=repo_drive, data_dir=local_data)
        == repo_drive / "vs30" / "vs30_turkey.tif"
    )
    assert (
        P.resolve_data_path("faults", "only_local.geojson", data_drive=repo_drive, data_dir=local_data)
        == local_data / "faults" / "only_local.geojson"
    )

    # 3) Ortam değişkeni MMI_MAPPER_DATA_DRIVE öncelikli, boş/eksik değer güvenli fallback verir
    env_drive = tmp_path / "env_drive"
    (env_drive / "data" / "faults").mkdir(parents=True)
    (env_drive / "data" / "faults" / "nested.geojson").write_text("{}", encoding="utf-8")
    monkeypatch.setenv(P.DATA_DRIVE_ENV, str(env_drive))
    assert P.get_data_drive_dir(repo_root=fake_repo) == env_drive
    assert (
        P.resolve_data_path("faults", "nested.geojson", data_dir=local_data)
        == env_drive / "data" / "faults" / "nested.geojson"
    )
    assert P.resolve_output_dir(results_dir=local_results) == env_drive / "outputs"
    assert P.resolve_output_dir("outputs", results_dir=local_results) == env_drive / "outputs"
    out_bench = P.resolve_output_dir("benchmark", results_dir=local_results, create=True)
    assert out_bench == env_drive / "outputs" / "benchmark" and out_bench.is_dir()

    # Windows ayırıcılı göreli yol çözümü
    assert (
        P.resolve_repo_path(r"data\faults\nested.geojson", repo_root=fake_repo)
        == env_drive / "data" / "faults" / "nested.geojson"
    )

    # Boş veya var olmayan ortam değişkeni -> None ve local fallback
    monkeypatch.setenv(P.DATA_DRIVE_ENV, "")
    assert P.get_data_drive_dir(repo_root=fake_repo) is None
    assert P.resolve_output_dir(results_dir=local_results) == local_results

    monkeypatch.setenv(P.DATA_DRIVE_ENV, str(tmp_path / "does_not_exist"))
    assert P.get_data_drive_dir(repo_root=fake_repo) is None
    assert P.resolve_data_path("vs30", "vs30_turkey.tif", data_dir=local_data) == local_data / "vs30" / "vs30_turkey.tif"

    # Çekirdek modül yollarının tamamı mevcut
    for p in (rupture.GEM_TURKEY, site.DEFAULT_RASTER, O.KOERI, E.EVENTS_CSV, E.USGS_OBS, ml.DEFAULT_MODEL_PATH):
        assert Path(p).exists()


def test_koeri_quality_flags_synthetic_and_real():
    synth = pd.DataFrame({
        "ev_depth_km": [10.0, 80.0, 2.5, 80.1, 252.0, 12.0, 116.5],
        "snr_db": [np.nan, 0.0, 12.0, np.nan, 15.0, -0.5, -0.23],
    })
    flagged = O.add_quality_flags(synth, dataset="koeri")
    assert len(flagged) == len(synth)
    assert flagged["is_crustal"].tolist() == [True, True, True, False, False, True, False]
    assert flagged["snr_ok"].tolist() == [True, True, True, True, True, False, False]
    assert flagged["qc_pass"].tolist() == [True, True, True, False, False, False, False]
    assert flagged["qc_reason"].tolist() == [
        "ok",
        "ok",
        "ok",
        "non_crustal_depth",
        "non_crustal_depth",
        "negative_snr",
        "non_crustal_depth;negative_snr",
    ]

    empty = O.add_quality_flags(pd.DataFrame(columns=["ev_depth_km", "snr_db"]), dataset="koeri")
    assert len(empty) == 0 and {"is_crustal", "snr_ok", "qc_pass", "qc_reason"} <= set(empty.columns)

    koeri = O.load_koeri()
    assert len(koeri) == 949  # Ham satırlar silinmemeli
    assert int((~koeri["is_crustal"]).sum()) == 19
    assert int(koeri.loc[koeri["snr_db"].isna(), "snr_ok"].all()) == 1
    assert int((~koeri["snr_ok"]).sum()) == 7
    assert int(koeri["qc_pass"].sum()) == 924
    assert int((~koeri["qc_pass"]).sum()) == 25
    assert (koeri.loc[koeri["ev_depth_km"] > 80.0, "is_crustal"] == False).all()  # noqa: E712
    assert (koeri.loc[koeri["snr_db"] < 0.0, "snr_ok"] == False).all()  # noqa: E712


def test_duzce_daphne_quality_flags_real_and_synthetic():
    duzce = E.usgs_observations("usp0009hev")
    assert len(duzce) == 86  # Ham satırlar silinmemeli
    daphne_mask = duzce["network"].fillna("").astype(str).str.upper() == "DAPHNE"
    assert int(daphne_mask.sum()) == 8
    assert (~duzce.loc[daphne_mask, "qc_pass"]).all()
    assert (duzce.loc[daphne_mask, "qc_reason"] == "duzce_daphne_anomaly").all()
    assert duzce.loc[~daphne_mask, "qc_pass"].all()
    assert (duzce.loc[~daphne_mask, "qc_reason"] == "ok").all()

    km = E.usgs_observations("us6000jllz")
    assert len(km) == 447 and km["qc_pass"].all()

    # source etiketi üzerinden eşleşme + başka olayda DAPHNE yanlış bayraklanmamalı
    synth = pd.DataFrame({
        "event_id": ["usp0009hev", "usp0009hev", "us6000jllz"],
        "source": ["DAPHNE (ShakeMap)", "istasyon (ShakeMap)", "DAPHNE (ShakeMap)"],
        "obs_mmi": [6.5, 5.5, 6.0],
    })
    out = O.add_quality_flags(synth, dataset="usgs")
    assert out["qc_pass"].tolist() == [False, True, True]
    assert out["qc_reason"].tolist() == ["duzce_daphne_anomaly", "ok", "ok"]


def test_dist_bins_keeps_far_field_over_1000_km():
    assert np.isposinf(B.DIST_BINS[-1])
    df = pd.DataFrame({
        "rrup": [10.0, 45.0, 250.0, 1000.0, 1251.2, 2129.0, 2407.0],
        "res_lt_mean": [0.1, -0.2, 0.3, -0.1, 0.4, -0.3, 0.2],
        "res_lt_p50": [0.1, -0.2, 0.3, -0.1, 0.4, -0.3, 0.2],
    })
    df["uzaklık"] = pd.cut(df["rrup"], B.DIST_BINS)
    assert df["uzaklık"].isna().sum() == 0

    m = B.metrics(df, "uzaklık")
    lt_rows = m[m["model"] == B.LABELS["lt_mean"]]
    assert int(lt_rows["N"].sum()) == len(df)
    far_row = lt_rows[lt_rows["grup"].astype(str).str.contains("inf")]
    assert len(far_row) == 1 and int(far_row["N"].iloc[0]) == 3


def test_scripts_do_not_globally_ignore_mmi_mapper_warnings():
    for rel in ("scripts/run_benchmark.py", "scripts/train_residual_model.py", "scripts/make_figures.py"):
        path = P.REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        assert 'warnings.filterwarnings("ignore")' not in src
        assert "warnings.filterwarnings('ignore')" not in src

    # run_benchmark uyarı yapılandırması mmi_mapper UserWarning'ini yutmamalı
    spec = importlib.util.spec_from_file_location("run_benchmark_mod", P.REPO_ROOT / "scripts" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        mod._configure_warnings()
        from mmi_mapper import ipe

        ipe.bayrak2019(5.0, [50.0], 252.0)
    assert any(issubclass(w.category, UserWarning) and "derinlik" in str(w.message) for w in rec)
