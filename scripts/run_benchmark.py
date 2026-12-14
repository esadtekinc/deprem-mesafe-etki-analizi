"""Aşama 3 — doğrulama benchmark'ı.

    python scripts/run_benchmark.py

Gözlem kümeleri
---------------
1. Kahramanmaraş 2023 (us6000jllz Mw 7.8, us6000jlqa Mw 7.5): USGS DYFI + ShakeMap'teki AFAD ve KOERI istasyonları.
2. Altı büyük deprem (Kahramanmaraş ×2, Elazığ 2020, Sisam 2020, Düzce 1999, İzmit 1999): DYFI, istasyonlar ve
   ShakeMap'teki makrosismik saha şiddetleri (data/observations/usgs_observations.csv, data/events.csv).
3. Türkiye Mw ≥ 6.0 depremleri (KOERI tablosu).
4. Tüm KOERI kayıtları (Mw 4.3–7.8) — Aşama 4'teki ML modeli bu artık tablosunu kullanır.

Ek gözlemler: data/raw/<event_id>/afad_stations.csv (TADAS) ve field_map.csv (saha haritası) varsa eklenir.
Tablo/rapor çıktıları results/ klasörüne, ağır PNG grafikleri data_drive/ mevcutsa data_drive/outputs/ altına yazılır.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _configure_warnings() -> None:
    """Yalnızca bilinen 3. parti gürültü uyarılarını bastır; mmi_mapper uyarılarını yutma."""
    warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^(openquake|matplotlib|pyparsing)(\.|$)")
    warnings.filterwarnings("ignore", category=PendingDeprecationWarning, module=r"^(openquake|matplotlib|pyparsing)(\.|$)")
    try:
        from pyparsing import PyparsingDeprecationWarning
    except ImportError:
        PyparsingDeprecationWarning = None
    if PyparsingDeprecationWarning is not None:
        warnings.filterwarnings("ignore", category=PyparsingDeprecationWarning)


_configure_warnings()

from mmi_mapper import benchmark as B  # noqa: E402
from mmi_mapper import events as E  # noqa: E402
from mmi_mapper import observations as O  # noqa: E402
from mmi_mapper import paths as P  # noqa: E402
from mmi_mapper.model import Event  # noqa: E402
from mmi_mapper.uncertainty import LogicTree  # noqa: E402

RES = P.RESULTS_DIR
KAHRAMANMARAS = ["us6000jllz", "us6000jlqa"]
SHOW = ("legacy", "allen2012_rrup", "bayrak2019", "kale2015_wgrw12", "akkar2014_wgrw12", "lt_mean", "lt_p50")


def resolve_eval_dir(create: bool = True) -> Path:
    """Satır bazlı PIT ve δB_e/δW_es tanı çıktıları için dizin (``data_drive/eval/``, yoksa ``results/eval/``)."""
    out_root = P.resolve_output_dir(create=False)
    eval_dir = (out_root.parent / "eval") if out_root != RES and out_root.name == "outputs" else (out_root / "eval")
    if create:
        eval_dir.mkdir(parents=True, exist_ok=True)
    return eval_dir


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def event_from_koeri(d: pd.DataFrame, eid: str) -> Event:
    r = d[d.event_id == eid].iloc[0]
    return Event(mag=float(r.mw), lat=float(r.ev_lat), lon=float(r.ev_lon), depth=float(r.ev_depth_km), event_id=eid)


usgs_events = E.load_events


def run_usgs_events(event_ids, geometry="auto"):
    """``geometry``: 'auto' (data/events.csv'deki seçim), 'gem' (GEM + Thingbaijam) ya da 'point'."""
    evs = E.load_events()
    parts, rups = [], {}
    for eid in event_ids:
        ev = E.get_event(eid, evs)
        rup = E.event_rupture(eid, geometry, evs)
        res, rup = B.predict_for_observations(ev, E.usgs_observations(eid), rupture=rup)
        res["event_id"], res["event"] = eid, evs.loc[eid, "name"]
        parts.append(res)
        rups[eid] = rup
    return pd.concat(parts, ignore_index=True), rups


def run_koeri_events(koeri: pd.DataFrame, event_ids) -> pd.DataFrame:
    has_loaded = {"lat", "lon", "obs_mmi", "qc_pass"} <= set(koeri.columns)
    parts = []
    for eid in event_ids:
        ev = event_from_koeri(koeri, eid)
        obs = koeri[koeri.event_id == eid].copy() if has_loaded else O.load_koeri(event_id=eid)
        res, _ = B.predict_for_observations(ev, obs)
        res["event_id"] = eid
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


def md_table(df: pd.DataFrame, cols=("model", "N", "sapma", "RMSE", "MAE"), digits: int = 2) -> str:
    d = df[list(cols)].copy()
    signed = {"sapma", "sapma_ham", "sapma_qc", "delta_RMSE", "bias_ln", "reml_bias_ln"}
    int_cols = {"N", "N_ham", "N_qc", "N_yakın", "n_events", "n_ge_7", "n_ge_8"}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = []
        for k, v in r.items():
            if k in int_cols and pd.notna(v):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("-")
                elif k in signed:
                    cells.append(f"{v:+.{digits}f}")
                else:
                    cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def shown(m: pd.DataFrame) -> pd.DataFrame:
    return m[m.model.isin([B.LABELS[k] for k in SHOW])]


def qc_comparison_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Ham (tüm satırlar) ve QC-temiz (``qc_pass == True``) metriklerini yan yana üretir."""
    m_raw = B.metrics(df).drop(columns=["grup", "std"])
    qc_df = df[df["qc_pass"].astype(bool)] if "qc_pass" in df.columns else df
    m_qc = B.metrics(qc_df).drop(columns=["grup", "std"])
    merged = m_raw.merge(m_qc, on="model", how="left", suffixes=("_ham", "_qc"))
    merged.insert(0, "küme", name)
    merged["delta_RMSE"] = merged["RMSE_qc"] - merged["RMSE_ham"]
    return merged[
        ["küme", "model", "N_ham", "sapma_ham", "RMSE_ham", "MAE_ham",
         "N_qc", "sapma_qc", "RMSE_qc", "MAE_qc", "delta_RMSE"]
    ]


def qc_flag_note(df: pd.DataFrame) -> str:
    if "qc_pass" not in df.columns:
        return "Kalite bayrağı yok."
    n_tot = len(df)
    n_ok = int(df["qc_pass"].astype(bool).sum())
    n_flag = n_tot - n_ok
    if n_flag == 0:
        return f"QC-temiz (`qc_pass == True`): {n_ok}/{n_tot} (işaretli satır yok)."
    reasons = df.loc[~df["qc_pass"].astype(bool), "qc_reason"].value_counts()
    detail = ", ".join(f"`{k}`: {int(v)}" for k, v in reasons.items())
    return f"QC-temiz (`qc_pass == True`): {n_ok}/{n_tot} ({n_flag} satır işaretli — {detail})."


def plot_markdown_ref(plot_dir: Path, res_dir: Path, filename: str) -> str:
    target = plot_dir / filename
    if plot_dir == res_dir:
        return f"![]({filename})"
    try:
        rel = target.relative_to(P.REPO_ROOT).as_posix()
    except ValueError:
        rel = Path(plot_dir.name, filename).as_posix()
    return f"_Grafik çıktısı: `{rel}`_"


def geometry_table(event_ids, near_ref: pd.DataFrame) -> pd.DataFrame:
    """Aynı gözlemler, üç geometri. Yakın alan: seçili (USGS/otomatik) faya Rjb ≤ 50 km."""
    near = near_ref.rjb.to_numpy() <= 50
    rows = []
    for geom, lab in (("point", "Nokta kaynak"), ("gem", "GEM izi + Thingbaijam 2017 (otomatik)"),
                      ("auto", "USGS fayı (ShakeMap / FFM; yoksa GEM)")):
        r_, _ = run_usgs_events(event_ids, geometry=geom)
        for m in ("allen2012_rrup", "kale2015_wgrw12", "lt_mean", "lt_p50"):
            rr = r_[f"res_{m}"].to_numpy()
            rows.append(dict(geometri=lab, model=B.LABELS[m], N=len(rr), sapma=float(rr.mean()),
                             RMSE=float(np.sqrt((rr**2).mean())), N_yakın=int(near.sum()),
                             RMSE_yakın=float(np.sqrt((rr[near] ** 2).mean()))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    RES.mkdir(parents=True, exist_ok=True)
    plot_dir = P.resolve_output_dir(create=True)
    eval_dir = resolve_eval_dir(create=True)
    koeri = O.load_koeri()
    evs = usgs_events()
    qc_parts: list[pd.DataFrame] = []
    plot_note = (
        "Grafikler `results/` klasörüne yazılmıştır."
        if plot_dir == RES
        else "Ağır PNG grafikleri `data_drive/outputs/` altına yönlendirilmiştir (`results/` ikili dosya şişmesini önlemek için)."
    )
    eval_note = (
        "Satır bazlı PIT ve δB_e/δW_es tanı dosyaları `results/eval/` klasörüne yazılmıştır."
        if eval_dir.parent == RES
        else "Satır bazlı PIT ve δB_e/δW_es tanı dosyaları `data_drive/eval/` altına yönlendirilmiştir."
    )
    summary = [
        "# Benchmark sonuçları",
        "",
        "Otomatik üretilmiştir: `python scripts/run_benchmark.py`. Artık = gözlem − tahmin (MMI);",
        "negatif sapma modelin fazla tahmin ettiğini gösterir. Enstrümantal gözlemlerde PGV, Worden vd. (2012)",
        "ile MMI'ya çevrilmiştir. GMPE → GMICE belirsizlik yayılımı 21 noktalı Gauss–Hermite tümlemesi ile yapılır.",
        "Vs30 tüm noktalarda USGS Global Vs30 rasterinden alınmıştır.",
        f"Ham satırlar silinmeden kalite bayrakları (`qc_pass`, `qc_reason`) eklenir ve her kümede ham ile QC-temiz",
        f"metrikler şeffaf biçimde birlikte raporlanır. {plot_note} {eval_note}",
        "",
    ]

    # 1) Kahramanmaraş -------------------------------------------------------
    km, rups = run_usgs_events(KAHRAMANMARAS)
    km.to_csv(RES / "residuals_kahramanmaras.csv", index=False, float_format="%.4f", encoding="utf-8")
    m_km = B.metrics(km)
    m_km.to_csv(RES / "metrics_kahramanmaras.csv", index=False, float_format="%.3f", encoding="utf-8")
    qc_km = qc_comparison_table("Kahramanmaraş 2023", km)
    qc_parts.append(qc_km)
    m_src = B.metrics(km, "source")
    m_src.to_csv(RES / "metrics_kahramanmaras_by_source.csv", index=False, float_format="%.3f", encoding="utf-8")
    km["uzaklık"] = pd.cut(km.rrup, B.DIST_BINS)
    B.metrics(km, "uzaklık").to_csv(RES / "metrics_kahramanmaras_by_distance.csv", index=False, float_format="%.3f",
                                    encoding="utf-8")
    B.plot_residuals(km, plot_dir / "residual_distance_kahramanmaras.png",
                     "Kahramanmaraş 2023 (Mw 7.8 + 7.5) — artık vs. Rrup")
    geo = geometry_table(KAHRAMANMARAS, km)
    geo.to_csv(RES / "geometry_sensitivity_kahramanmaras.csv", index=False, float_format="%.3f", encoding="utf-8")
    srcs = ", ".join(f"{k}: {v}" for k, v in km.source.value_counts().items())
    summary += ["## 1. Kahramanmaraş 2023", "", f"Gözlemler: {srcs}. {qc_flag_note(km)}", "",
                *(f"- {eid} ({evs.loc[eid, 'name']}): {r.source}, L = {r.length:.0f} km" for eid, r in rups.items()),
                "", md_table(m_km), "", "### Gözlem türüne göre", "",
                md_table(shown(m_src), cols=("grup", "model", "N", "sapma", "RMSE")), "",
                plot_markdown_ref(plot_dir, RES, "residual_distance_kahramanmaras.png"), "",
                "### Kaynak geometrisi duyarlılığı", "",
                "Aynı gözlemler, üç kaynak geometrisiyle. `RMSE_yakın`: USGS fayına Rjb ≤ 50 km olan noktalar.", "",
                md_table(geo, cols=("geometri", "model", "N", "sapma", "RMSE", "N_yakın", "RMSE_yakın")), ""]

    # 2) Altı büyük deprem ---------------------------------------------------
    six, rups6 = run_usgs_events(list(evs.index))
    six.to_csv(RES / "residuals_six_events.csv", index=False, float_format="%.4f", encoding="utf-8")
    m6e = B.metrics(six)
    m6e.to_csv(RES / "metrics_six_events.csv", index=False, float_format="%.3f", encoding="utf-8")
    qc_six = qc_comparison_table("Altı büyük deprem", six)
    qc_parts.append(qc_six)
    by_ev = B.metrics(six, "event")
    by_ev.to_csv(RES / "metrics_six_events_by_event.csv", index=False, float_format="%.3f", encoding="utf-8")
    by_type = B.metrics(six, "obs_type")
    by_type.to_csv(RES / "metrics_six_events_by_obs_type.csv", index=False, float_format="%.3f", encoding="utf-8")
    piv = shown(by_ev).pivot(index="grup", columns="model", values="RMSE")[[B.LABELS[k] for k in SHOW]]
    n_ev = six.groupby("event").size()
    piv.insert(0, "N", n_ev)
    piv = piv.loc[[evs.loc[e, "name"] for e in evs.index]]
    piv.round(3).to_csv(RES / "rmse_by_event.csv", encoding="utf-8")
    geo6 = geometry_table(list(evs.index), six)
    geo6.to_csv(RES / "geometry_sensitivity_six_events.csv", index=False, float_format="%.3f", encoding="utf-8")
    B.plot_residuals(six, plot_dir / "residual_distance_six_events.png",
                     f"Altı büyük deprem ({len(six)} gözlem) — artık vs. Rrup")
    B.plot_residuals(six, plot_dir / "residual_vs30_six_events.png", "Altı büyük deprem — artık vs. Vs30",
                     xcol="vs30", xlabel="Vs30 (m/s)")
    ev_lines = [f"- {evs.loc[e, 'name']} (Mw {evs.loc[e, 'mag']}, `{e}`): {rups6[e].source}, "
                f"L = {rups6[e].length:.0f} km; " + ", ".join(f"{k}: {v}" for k, v in
                                                           six[six.event_id == e].source.value_counts().items())
                for e in evs.index]
    piv_md = ["| Deprem | N | " + " | ".join(piv.columns[1:]) + " |", "|---" * (len(piv.columns) + 1) + "|"]
    piv_md += [f"| {i} | {int(r.N)} | " + " | ".join(f"{v:.2f}" for v in r.iloc[1:]) + " |" for i, r in piv.iterrows()]
    duzce_qc = qc_comparison_table("Düzce 1999", six[six.event_id == "usp0009hev"])
    summary += [f"## 2. Altı büyük deprem ({len(six)} gözlem)", "",
                "Fay seçimi: ShakeMap `rupture.json` → USGS FFM → GEM otomatik. Bir USGS dosyası, uzunluğu",
                "Thingbaijam vd. (2017) medyanının en az yarısıysa kabul edilir (bazı eski ShakeMap Atlas fayları",
                f"yalnızca 5–20 km'lik tek parçadır). {qc_flag_note(six)}", "", *ev_lines, "",
                md_table(m6e), "",
                "### Ham vs QC-temiz (`qc_pass == True`, Düzce DAPHNE hariç)", "",
                md_table(qc_six, cols=("model", "N_ham", "RMSE_ham", "N_qc", "RMSE_qc", "delta_RMSE"), digits=3), "",
                "#### Düzce 1999 (`usp0009hev`) — Ham vs QC-temiz", "",
                md_table(duzce_qc, cols=("model", "N_ham", "RMSE_ham", "N_qc", "RMSE_qc", "delta_RMSE"), digits=3), "",
                "### Deprem bazında RMSE", "", *piv_md, "",
                "### Gözlem türüne göre", "", md_table(shown(by_type), cols=("grup", "model", "N", "sapma", "RMSE")), "",
                "### Kaynak geometrisi duyarlılığı (altı deprem)", "",
                md_table(geo6, cols=("geometri", "model", "N", "sapma", "RMSE", "N_yakın", "RMSE_yakın")), "",
                plot_markdown_ref(plot_dir, RES, "residual_distance_six_events.png"), "",
                plot_markdown_ref(plot_dir, RES, "residual_vs30_six_events.png"), ""]

    # 3) KOERI Mw >= 6 -------------------------------------------------------
    big = sorted(koeri[koeri.mw >= 6.0].event_id.unique())
    m6 = run_koeri_events(koeri, big)
    m6.to_csv(RES / "residuals_m6.csv", index=False, float_format="%.4f", encoding="utf-8")
    m_m6 = B.metrics(m6)
    m_m6.to_csv(RES / "metrics_m6.csv", index=False, float_format="%.3f", encoding="utf-8")
    qc_m6 = qc_comparison_table("KOERI Mw ≥ 6.0", m6)
    qc_parts.append(qc_m6)
    B.plot_residuals(m6, plot_dir / "residual_distance_m6.png",
                     f"Türkiye Mw ≥ 6.0 ({len(big)} deprem, KOERI) — artık vs. Rrup")
    B.plot_obs_vs_pred(m6, plot_dir / "obs_vs_pred_m6.png", "Türkiye Mw ≥ 6.0 — gözlem vs. tahmin")
    summary += [f"## 3. Türkiye Mw ≥ 6.0 — KOERI ({len(big)} deprem, {len(m6)} kayıt)", "",
                f"Fay: Mw ≥ 6.5 için GEM otomatik, daha küçükler nokta kaynak. PGV geometrik ortalama. {qc_flag_note(m6)}", "",
                md_table(m_m6), "",
                "### Ham vs QC-temiz (`qc_pass == True`)", "",
                md_table(qc_m6, cols=("model", "N_ham", "RMSE_ham", "N_qc", "RMSE_qc", "delta_RMSE"), digits=3), "",
                plot_markdown_ref(plot_dir, RES, "residual_distance_m6.png"), "",
                plot_markdown_ref(plot_dir, RES, "obs_vs_pred_m6.png"), ""]

    # 4) Tüm KOERI -----------------------------------------------------------
    allres = run_koeri_events(koeri, sorted(koeri.event_id.unique()))
    allres.to_csv(RES / "residuals_koeri_all.csv", index=False, float_format="%.4f", encoding="utf-8")
    m_all = B.metrics(allres)
    m_all.to_csv(RES / "metrics_koeri_all.csv", index=False, float_format="%.3f", encoding="utf-8")
    qc_all = qc_comparison_table("Tüm KOERI", allres)
    qc_parts.append(qc_all)
    allres["uzaklık"] = pd.cut(allres.rrup, B.DIST_BINS)
    B.metrics(allres, "uzaklık").to_csv(RES / "metrics_koeri_all_by_distance.csv", index=False, float_format="%.3f",
                                        encoding="utf-8")
    B.plot_residuals(allres, plot_dir / "residual_distance_koeri_all.png",
                     f"Tüm KOERI kayıtları ({allres.event_id.nunique()} deprem, Mw 4.3–7.8) — artık vs. Rrup")
    B.plot_residuals(allres, plot_dir / "residual_vs30_koeri_all.png", "Tüm KOERI kayıtları — artık vs. Vs30",
                     xcol="vs30", xlabel="Vs30 (m/s)")
    summary += [f"## 4. Tüm KOERI kayıtları ({allres.event_id.nunique()} deprem, {len(allres)} kayıt)", "",
                qc_flag_note(allres), "",
                md_table(m_all), "",
                "### Ham vs QC-temiz (`qc_pass == True`)", "",
                md_table(qc_all, cols=("model", "N_ham", "RMSE_ham", "N_qc", "RMSE_qc", "delta_RMSE"), digits=3), "",
                plot_markdown_ref(plot_dir, RES, "residual_distance_koeri_all.png"), "",
                plot_markdown_ref(plot_dir, RES, "residual_vs30_koeri_all.png"), ""]

    # Toplu Ham vs QC-temiz CSV ve özet tablo --------------------------------
    qc_df = pd.concat(qc_parts, ignore_index=True)
    qc_df.to_csv(RES / "metrics_qc_comparison.csv", index=False, float_format="%.3f", encoding="utf-8")
    lt_qc = qc_df[qc_df["model"].isin([B.LABELS["lt_mean"], B.LABELS["lt_p50"]])]
    summary += ["## 5. Ham vs QC-temiz Özeti (Mantık Ağacı)", "",
                md_table(lt_qc, cols=("küme", "model", "N_ham", "RMSE_ham", "N_qc", "RMSE_qc", "delta_RMSE"), digits=3),
                ""]

    # 6) Duyarlılık: enstrümantal gözlemin GMICE seçimi ----------------------
    sens = []
    for name, d in (("Altı deprem (enstrümantal)", six[six.obs_type == "enstrümantal"]), ("KOERI Mw ≥ 6", m6),
                    ("Tüm KOERI", allres)):
        for m in ("allen2012_rrup", "kale2015_wgrw12", "kale2015_ba14", "lt_mean", "lt_p50"):
            for obs_col, lab in (("obs_mmi", "WGRW12"), ("obs_mmi_ba14", "Bilal & Askan")):
                r = d[obs_col] - d[m]
                sens.append(dict(küme=name, model=B.LABELS[m], gözlem_GMICE=lab, N=len(r), sapma=r.mean(),
                                 RMSE=float(np.sqrt((r**2).mean()))))
    sens = pd.DataFrame(sens)
    sens.to_csv(RES / "sensitivity_observed_gmice.csv", index=False, float_format="%.3f", encoding="utf-8")
    summary += ["## 6. Duyarlılık: enstrümantal gözlemin GMICE seçimi", "",
                "Enstrümantal 'gözlem' de bir dönüşüm denklemine bağlıdır. Aynı PGV kayıtları WGRW12 ve",
                "Bilal & Askan 2014 ile MMI'ya çevrildiğinde metrikler aşağıdaki gibi değişir.", "",
                md_table(sens[sens.küme != "Tüm KOERI"], cols=("küme", "model", "gözlem_GMICE", "N", "sapma", "RMSE")),
                ""]

    # 7) Olasılıksal kalibrasyon paketi (4 küme × varsayılan & çoklu-GMPE) ---
    datasets = [
        ("Kahramanmaraş 2023", "kahramanmaras", km),
        ("Altı büyük deprem", "six_events", six),
        ("KOERI Mw ≥ 6.0", "m6", m6),
        ("Tüm KOERI", "koeri_all", allres),
    ]
    multi_tree = LogicTree.multi_gmpe()
    cal_parts: list[pd.DataFrame] = []
    for ds_name, slug, ds_df in datasets:
        c_def = B.calibration_metrics(ds_df, tree=None, label="Mantık ağacı (varsayılan, 4 dal)")
        c_def.insert(0, "küme", ds_name)
        c_def = c_def.drop(columns=["grup"])
        cal_parts.append(c_def)

        c_mul = B.calibration_metrics(ds_df, tree=multi_tree, label="Mantık ağacı (çoklu GMPE, 6 dal)")
        c_mul.insert(0, "küme", ds_name)
        c_mul = c_mul.drop(columns=["grup"])
        cal_parts.append(c_mul)

        # Satır bazlı PIT / CRPS / NLL tanıları -> data_drive/eval/ (yoksa results/eval/)
        pit_def = B.calibration_diagnostics(ds_df, tree=None)
        pit_def.to_csv(eval_dir / f"pit_{slug}.csv", index=False, float_format="%.5f", encoding="utf-8")
        pit_mul = B.calibration_diagnostics(ds_df, tree=multi_tree)
        pit_mul.to_csv(eval_dir / f"pit_{slug}_multi_gmpe.csv", index=False, float_format="%.5f", encoding="utf-8")

    cal_df = pd.concat(cal_parts, ignore_index=True)
    cal_df.to_csv(RES / "calibration_metrics.csv", index=False, float_format="%.4f", encoding="utf-8")
    summary += [
        "## 7. Olasılıksal kalibrasyon metrikleri",
        "",
        "Karışım dağılımı (`LogicTree`) için %68 kapsam (`obs_mmi ∈ [lt_p16, lt_p84]`), kapalı-form Normal karışım",
        "CRPS, NLL, PIT uniformluk özeti (ideal: ortalama `0.50`, std `0.289`) ve sınıf-sınırı tutarlı Brier skorları",
        "(`p_ge_7` eşik `6.5`, `p_ge_8` eşik `7.5`).",
        "",
        md_table(
            cal_df,
            cols=("küme", "model", "N", "coverage_68", "crps", "nll", "pit_mean", "pit_std", "brier_ge_7", "brier_ge_8"),
            digits=3,
        ),
        "",
    ]

    # 8) Döngüselsiz ln(PGV) GMPE doğrulaması ve δB_e / δW_es ayrıştırması ---
    pgv_parts: list[pd.DataFrame] = []
    for ds_name, slug, ds_df in datasets:
        pm = B.pgv_gmpe_metrics(ds_df, gmpe_keys=("kale2015", "akkar2014"))
        if pm.empty:
            continue
        pm.insert(0, "küme", ds_name)
        pm = pm.drop(columns=["grup"])
        pgv_parts.append(pm)
        for gk in ("kale2015", "akkar2014"):
            r_diag, ev_diag = B.pgv_gmpe_diagnostics(ds_df, gmpe_key=gk)
            if not r_diag.empty:
                r_diag.to_csv(eval_dir / f"pgv_residuals_{slug}_{gk}.csv", index=False, float_format="%.5f", encoding="utf-8")
                ev_diag.to_csv(eval_dir / f"pgv_event_terms_{slug}_{gk}.csv", index=False, float_format="%.5f", encoding="utf-8")

    pgv_df = pd.concat(pgv_parts, ignore_index=True)
    pgv_df.to_csv(RES / "pgv_gmpe_metrics.csv", index=False, float_format="%.4f", encoding="utf-8")
    summary += [
        "## 8. Döngüselsiz ln(PGV) GMPE doğrulaması ve δB_e / δW_es ayrıştırması",
        "",
        "Enstrümantal PGV gözlemleri (`pgv_cms > 0`) için GMICE çevrimi olmadan doğrudan `ln(PGV)` uzayında",
        "GMPE doğrulaması ve REML olay-arası (`τ_emp`) / olay-içi (`φ_emp`) artık ayrıştırması.",
        "",
        md_table(
            pgv_df,
            cols=("küme", "gmpe", "N", "n_events", "bias_ln", "reml_bias_ln", "rmse_ln",
                  "tau_emp", "phi_emp", "sigma_emp", "tau_model", "phi_model", "sigma_model", "coverage_68_ln"),
            digits=3,
        ),
        "",
    ]

    summary += ["## Sınırlamalar", "",
                "- ShakeMap istasyon PGV'leri büyük yatay bileşendir; Kale 2015 ve Akkar 2014 geometrik ortalama verir (≈0,1–0,3 MMI).",
                "- Makrosismik saha şiddetleri ShakeMap'teki haliyle kullanıldı (1999 depremlerinin gözlenen",
                "  şiddetleri, Sisam 2020 için EMSC); ölçek dönüşümü uygulanmadı.",
                "- Düzce 1999 için USGS FFM yok ve ShakeMap Atlas fayı 5 km'lik tek parça; GEM otomatik fay kullanıldı.",
                "- Albayrak vd. (2024) saha haritası ve TADAS tabloları dahil değildir (`data/raw/<event_id>/`).",
                "- KOERI veri setinin PGA'ları kaynak belgesine göre Akkar vd. (2014)'e kıyasla log10'da ~0,24 düşüktür.",
                "- Bayrak 2019, MMI ≥ 4 ve Mw ≥ 4.5, 3 ≤ h ≤ 80 km için türetilmiştir; derinlik dışı kayıtlarda NaN döndürür ve mantık ağacı kalan dalları yeniden normalize eder.",
                ""]
    (RES / "README.md").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
