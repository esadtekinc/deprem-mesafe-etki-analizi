# Benchmark sonuçları

Otomatik üretilmiştir: `python scripts/run_benchmark.py`. Artık = gözlem − tahmin (MMI);
negatif sapma modelin fazla tahmin ettiğini gösterir. Enstrümantal gözlemlerde PGV, Worden vd. (2012)
ile MMI'ya çevrilmiştir. GMPE → GMICE belirsizlik yayılımı 21 noktalı Gauss–Hermite tümlemesi ile yapılır.
Vs30 tüm noktalarda USGS Global Vs30 rasterinden alınmıştır.
Ham satırlar silinmeden kalite bayrakları (`qc_pass`, `qc_reason`) eklenir ve her kümede ham ile QC-temiz
metrikler şeffaf biçimde birlikte raporlanır. Ağır PNG grafikleri `data_drive/outputs/` altına yönlendirilmiştir (`results/` ikili dosya şişmesini önlemek için). Satır bazlı PIT ve δB_e/δW_es tanı dosyaları `data_drive/eval/` altına yönlendirilmiştir.

## 1. Kahramanmaraş 2023

Gözlemler: AFAD (ShakeMap): 296, USGS DYFI: 248, KOERI (ShakeMap): 34, istasyon (ShakeMap): 5. QC-temiz (`qc_pass == True`): 583/583 (işaretli satır yok).

- us6000jllz (Kahramanmaraş (Pazarcık) 2023): us6000jllz_shakemap.geojson, L = 329 km
- us6000jlqa (Kahramanmaraş (Elbistan) 2023): us6000jlqa_shakemap.geojson, L = 136 km

| model | N | sapma | RMSE | MAE |
|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 583 | -1.77 | 2.07 | 1.86 |
| Allen 2012 · Rhyp | 583 | -0.08 | 1.05 | 0.84 |
| Allen 2012 · Rrup | 583 | +0.08 | 0.88 | 0.71 |
| Bayrak 2019 · R3 | 583 | +0.09 | 1.01 | 0.79 |
| Kale 2015 → WGRW12 | 583 | +0.24 | 1.00 | 0.81 |
| Kale 2015 → Bilal & Askan 2014 | 583 | +0.02 | 0.90 | 0.72 |
| Akkar 2014 → WGRW12 | 583 | +0.02 | 1.03 | 0.83 |
| Akkar 2014 → Bilal & Askan 2014 | 583 | -0.35 | 1.00 | 0.78 |
| Mantık ağacı (ortalama) | 583 | +0.12 | 0.88 | 0.71 |
| Mantık ağacı (medyan) | 583 | +0.12 | 0.89 | 0.72 |

### Gözlem türüne göre

| grup | model | N | sapma | RMSE |
|---|---|---|---|---|
| AFAD (ShakeMap) | Eski formül (doğrulanmamış) | 296 | -1.42 | 1.71 |
| AFAD (ShakeMap) | Allen 2012 · Rrup | 296 | +0.43 | 0.82 |
| AFAD (ShakeMap) | Bayrak 2019 · R3 | 296 | +0.46 | 1.02 |
| AFAD (ShakeMap) | Kale 2015 → WGRW12 | 296 | +0.66 | 0.96 |
| AFAD (ShakeMap) | Akkar 2014 → WGRW12 | 296 | +0.47 | 0.87 |
| AFAD (ShakeMap) | Mantık ağacı (ortalama) | 296 | +0.46 | 0.82 |
| AFAD (ShakeMap) | Mantık ağacı (medyan) | 296 | +0.47 | 0.83 |
| KOERI (ShakeMap) | Eski formül (doğrulanmamış) | 34 | -2.15 | 2.31 |
| KOERI (ShakeMap) | Allen 2012 · Rrup | 34 | -0.10 | 0.79 |
| KOERI (ShakeMap) | Bayrak 2019 · R3 | 34 | -0.22 | 0.76 |
| KOERI (ShakeMap) | Kale 2015 → WGRW12 | 34 | +0.15 | 0.90 |
| KOERI (ShakeMap) | Akkar 2014 → WGRW12 | 34 | -0.05 | 0.93 |
| KOERI (ShakeMap) | Mantık ağacı (ortalama) | 34 | +0.05 | 0.81 |
| KOERI (ShakeMap) | Mantık ağacı (medyan) | 34 | +0.04 | 0.81 |
| USGS DYFI | Eski formül (doğrulanmamış) | 248 | -2.14 | 2.40 |
| USGS DYFI | Allen 2012 · Rrup | 248 | -0.32 | 0.96 |
| USGS DYFI | Bayrak 2019 · R3 | 248 | -0.30 | 1.03 |
| USGS DYFI | Kale 2015 → WGRW12 | 248 | -0.25 | 1.07 |
| USGS DYFI | Akkar 2014 → WGRW12 | 248 | -0.50 | 1.22 |
| USGS DYFI | Mantık ağacı (ortalama) | 248 | -0.28 | 0.96 |
| USGS DYFI | Mantık ağacı (medyan) | 248 | -0.29 | 0.97 |
| istasyon (ShakeMap) | Eski formül (doğrulanmamış) | 5 | -1.86 | 2.14 |
| istasyon (ShakeMap) | Allen 2012 · Rrup | 5 | +0.07 | 0.74 |
| istasyon (ShakeMap) | Bayrak 2019 · R3 | 5 | -0.15 | 0.59 |
| istasyon (ShakeMap) | Kale 2015 → WGRW12 | 5 | +0.27 | 0.72 |
| istasyon (ShakeMap) | Akkar 2014 → WGRW12 | 5 | +0.08 | 0.72 |
| istasyon (ShakeMap) | Mantık ağacı (ortalama) | 5 | +0.21 | 0.61 |
| istasyon (ShakeMap) | Mantık ağacı (medyan) | 5 | +0.18 | 0.62 |

_Grafik çıktısı: `data_drive/outputs/residual_distance_kahramanmaras.png`_

### Kaynak geometrisi duyarlılığı

Aynı gözlemler, üç kaynak geometrisiyle. `RMSE_yakın`: USGS fayına Rjb ≤ 50 km olan noktalar.

| geometri | model | N | sapma | RMSE | N_yakın | RMSE_yakın |
|---|---|---|---|---|---|---|
| Nokta kaynak | Allen 2012 · Rrup | 583 | +0.47 | 1.20 | 68 | 2.30 |
| Nokta kaynak | Kale 2015 → WGRW12 | 583 | +0.59 | 1.36 | 68 | 2.64 |
| Nokta kaynak | Mantık ağacı (ortalama) | 583 | +0.29 | 1.10 | 68 | 2.03 |
| Nokta kaynak | Mantık ağacı (medyan) | 583 | +0.28 | 1.11 | 68 | 2.02 |
| GEM izi + Thingbaijam 2017 (otomatik) | Allen 2012 · Rrup | 583 | +0.11 | 0.91 | 68 | 1.18 |
| GEM izi + Thingbaijam 2017 (otomatik) | Kale 2015 → WGRW12 | 583 | +0.26 | 1.03 | 68 | 1.36 |
| GEM izi + Thingbaijam 2017 (otomatik) | Mantık ağacı (ortalama) | 583 | +0.15 | 0.91 | 68 | 1.10 |
| GEM izi + Thingbaijam 2017 (otomatik) | Mantık ağacı (medyan) | 583 | +0.15 | 0.92 | 68 | 1.12 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Allen 2012 · Rrup | 583 | +0.08 | 0.88 | 68 | 1.13 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Kale 2015 → WGRW12 | 583 | +0.24 | 1.00 | 68 | 1.33 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Mantık ağacı (ortalama) | 583 | +0.12 | 0.88 | 68 | 1.08 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Mantık ağacı (medyan) | 583 | +0.12 | 0.89 | 68 | 1.09 |

## 2. Altı büyük deprem (1324 gözlem)

Fay seçimi: ShakeMap `rupture.json` → USGS FFM → GEM otomatik. Bir USGS dosyası, uzunluğu
Thingbaijam vd. (2017) medyanının en az yarısıysa kabul edilir (bazı eski ShakeMap Atlas fayları
yalnızca 5–20 km'lik tek parçadır). QC-temiz (`qc_pass == True`): 1316/1324 (8 satır işaretli — `duzce_daphne_anomaly`: 8).

- Kahramanmaraş (Pazarcık) 2023 (Mw 7.8, `us6000jllz`): us6000jllz_shakemap.geojson, L = 329 km; AFAD (ShakeMap): 241, USGS DYFI: 186, KOERI (ShakeMap): 16, istasyon (ShakeMap): 4
- Kahramanmaraş (Elbistan) 2023 (Mw 7.5, `us6000jlqa`): us6000jlqa_shakemap.geojson, L = 136 km; USGS DYFI: 62, AFAD (ShakeMap): 55, KOERI (ShakeMap): 18, istasyon (ShakeMap): 1
- Elazığ (Sivrice) 2020 (Mw 6.7, `us60007ewc`): us60007ewc_shakemap.geojson, L = 37 km; KOERI (ShakeMap): 21, USGS DYFI: 18
- Sisam / İzmir 2020 (Mw 7.0, `us7000c7y0`): us7000c7y0_ffm.geojson, L = 40 km; makrosismik (ShakeMap): 325, USGS DYFI: 61, KOERI (ShakeMap): 53, istasyon (ShakeMap): 52
- Düzce 1999 (Mw 7.2, `usp0009hev`): GEM GAF-DB izi (ME_TRCS010) + Thingbaijam 2017, L = 91 km; istasyon (ShakeMap): 55, makrosismik (ShakeMap): 31
- Kocaeli (İzmit) 1999 (Mw 7.6, `usp0009d4z`): usp0009d4z_ffm.geojson, L = 175 km; makrosismik (ShakeMap): 91, istasyon (ShakeMap): 34

| model | N | sapma | RMSE | MAE |
|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 1324 | -2.01 | 2.29 | 2.07 |
| Allen 2012 · Rhyp | 1324 | -0.28 | 1.05 | 0.87 |
| Allen 2012 · Rrup | 1324 | -0.17 | 0.95 | 0.78 |
| Bayrak 2019 · R3 | 1324 | -0.48 | 1.21 | 0.99 |
| Kale 2015 → WGRW12 | 1324 | +0.01 | 0.97 | 0.78 |
| Kale 2015 → Bilal & Askan 2014 | 1324 | +0.01 | 1.05 | 0.82 |
| Akkar 2014 → WGRW12 | 1324 | -0.14 | 1.01 | 0.81 |
| Akkar 2014 → Bilal & Askan 2014 | 1324 | -0.27 | 1.07 | 0.83 |
| Mantık ağacı (ortalama) | 1324 | -0.08 | 0.92 | 0.74 |
| Mantık ağacı (medyan) | 1324 | -0.09 | 0.92 | 0.74 |

### Ham vs QC-temiz (`qc_pass == True`, Düzce DAPHNE hariç)

| model | N_ham | RMSE_ham | N_qc | RMSE_qc | delta_RMSE |
|---|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 1324 | 2.286 | 1316 | 2.290 | +0.004 |
| Allen 2012 · Rhyp | 1324 | 1.055 | 1316 | 1.054 | -0.000 |
| Allen 2012 · Rrup | 1324 | 0.949 | 1316 | 0.947 | -0.002 |
| Bayrak 2019 · R3 | 1324 | 1.212 | 1316 | 1.212 | +0.001 |
| Kale 2015 → WGRW12 | 1324 | 0.974 | 1316 | 0.972 | -0.002 |
| Kale 2015 → Bilal & Askan 2014 | 1324 | 1.053 | 1316 | 1.050 | -0.003 |
| Akkar 2014 → WGRW12 | 1324 | 1.005 | 1316 | 1.004 | -0.001 |
| Akkar 2014 → Bilal & Askan 2014 | 1324 | 1.068 | 1316 | 1.066 | -0.002 |
| Mantık ağacı (ortalama) | 1324 | 0.915 | 1316 | 0.913 | -0.002 |
| Mantık ağacı (medyan) | 1324 | 0.920 | 1316 | 0.918 | -0.002 |

#### Düzce 1999 (`usp0009hev`) — Ham vs QC-temiz

| model | N_ham | RMSE_ham | N_qc | RMSE_qc | delta_RMSE |
|---|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 86 | 2.061 | 78 | 2.115 | +0.055 |
| Allen 2012 · Rhyp | 86 | 1.058 | 78 | 1.050 | -0.008 |
| Allen 2012 · Rrup | 86 | 1.180 | 78 | 1.175 | -0.006 |
| Bayrak 2019 · R3 | 86 | 1.208 | 78 | 1.218 | +0.011 |
| Kale 2015 → WGRW12 | 86 | 1.101 | 78 | 1.083 | -0.018 |
| Kale 2015 → Bilal & Askan 2014 | 86 | 1.546 | 78 | 1.557 | +0.011 |
| Akkar 2014 → WGRW12 | 86 | 1.098 | 78 | 1.086 | -0.013 |
| Akkar 2014 → Bilal & Askan 2014 | 86 | 1.514 | 78 | 1.530 | +0.016 |
| Mantık ağacı (ortalama) | 86 | 1.200 | 78 | 1.196 | -0.004 |
| Mantık ağacı (medyan) | 86 | 1.186 | 78 | 1.181 | -0.005 |

### Deprem bazında RMSE

| Deprem | N | Eski formül (doğrulanmamış) | Allen 2012 · Rrup | Bayrak 2019 · R3 | Kale 2015 → WGRW12 | Akkar 2014 → WGRW12 | Mantık ağacı (ortalama) | Mantık ağacı (medyan) |
|---|---|---|---|---|---|---|---|---|
| Kahramanmaraş (Pazarcık) 2023 | 447 | 2.09 | 0.86 | 1.05 | 0.96 | 0.99 | 0.85 | 0.86 |
| Kahramanmaraş (Elbistan) 2023 | 136 | 1.99 | 0.95 | 0.87 | 1.13 | 1.15 | 0.98 | 0.99 |
| Elazığ (Sivrice) 2020 | 39 | 1.53 | 0.79 | 0.77 | 0.80 | 0.80 | 0.90 | 0.86 |
| Sisam / İzmir 2020 | 491 | 2.64 | 0.95 | 1.39 | 0.91 | 0.96 | 0.83 | 0.86 |
| Düzce 1999 | 86 | 2.06 | 1.18 | 1.21 | 1.10 | 1.10 | 1.20 | 1.19 |
| Kocaeli (İzmit) 1999 | 125 | 2.08 | 1.11 | 1.40 | 1.05 | 1.05 | 1.12 | 1.10 |

### Gözlem türüne göre

| grup | model | N | sapma | RMSE |
|---|---|---|---|---|
| DYFI | Eski formül (doğrulanmamış) | 327 | -2.18 | 2.42 |
| DYFI | Allen 2012 · Rrup | 327 | -0.34 | 0.96 |
| DYFI | Bayrak 2019 · R3 | 327 | -0.49 | 1.13 |
| DYFI | Kale 2015 → WGRW12 | 327 | -0.23 | 1.05 |
| DYFI | Akkar 2014 → WGRW12 | 327 | -0.45 | 1.17 |
| DYFI | Mantık ağacı (ortalama) | 327 | -0.26 | 0.94 |
| DYFI | Mantık ağacı (medyan) | 327 | -0.28 | 0.95 |
| enstrümantal | Eski formül (doğrulanmamış) | 550 | -1.75 | 2.00 |
| enstrümantal | Allen 2012 · Rrup | 550 | +0.09 | 0.85 |
| enstrümantal | Bayrak 2019 · R3 | 550 | -0.08 | 1.06 |
| enstrümantal | Kale 2015 → WGRW12 | 550 | +0.31 | 0.89 |
| enstrümantal | Akkar 2014 → WGRW12 | 550 | +0.15 | 0.85 |
| enstrümantal | Mantık ağacı (ortalama) | 550 | +0.18 | 0.85 |
| enstrümantal | Mantık ağacı (medyan) | 550 | +0.17 | 0.85 |
| makrosismik | Eski formül (doğrulanmamış) | 447 | -2.21 | 2.50 |
| makrosismik | Allen 2012 · Rrup | 447 | -0.37 | 1.05 |
| makrosismik | Bayrak 2019 · R3 | 447 | -0.96 | 1.42 |
| makrosismik | Kale 2015 → WGRW12 | 447 | -0.17 | 1.02 |
| makrosismik | Akkar 2014 → WGRW12 | 447 | -0.28 | 1.05 |
| makrosismik | Mantık ağacı (ortalama) | 447 | -0.27 | 0.97 |
| makrosismik | Mantık ağacı (medyan) | 447 | -0.28 | 0.98 |

### Kaynak geometrisi duyarlılığı (altı deprem)

| geometri | model | N | sapma | RMSE | N_yakın | RMSE_yakın |
|---|---|---|---|---|---|---|
| Nokta kaynak | Allen 2012 · Rrup | 1324 | +0.15 | 1.10 | 213 | 1.70 |
| Nokta kaynak | Kale 2015 → WGRW12 | 1324 | +0.25 | 1.19 | 213 | 1.86 |
| Nokta kaynak | Mantık ağacı (ortalama) | 1324 | -0.04 | 1.04 | 213 | 1.50 |
| Nokta kaynak | Mantık ağacı (medyan) | 1324 | -0.04 | 1.04 | 213 | 1.49 |
| GEM izi + Thingbaijam 2017 (otomatik) | Allen 2012 · Rrup | 1324 | -0.16 | 0.98 | 213 | 1.25 |
| GEM izi + Thingbaijam 2017 (otomatik) | Kale 2015 → WGRW12 | 1324 | +0.02 | 1.00 | 213 | 1.24 |
| GEM izi + Thingbaijam 2017 (otomatik) | Mantık ağacı (ortalama) | 1324 | -0.07 | 0.95 | 213 | 1.24 |
| GEM izi + Thingbaijam 2017 (otomatik) | Mantık ağacı (medyan) | 1324 | -0.08 | 0.96 | 213 | 1.23 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Allen 2012 · Rrup | 1324 | -0.17 | 0.95 | 213 | 1.18 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Kale 2015 → WGRW12 | 1324 | +0.01 | 0.97 | 213 | 1.18 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Mantık ağacı (ortalama) | 1324 | -0.08 | 0.92 | 213 | 1.17 |
| USGS fayı (ShakeMap / FFM; yoksa GEM) | Mantık ağacı (medyan) | 1324 | -0.09 | 0.92 | 213 | 1.16 |

_Grafik çıktısı: `data_drive/outputs/residual_distance_six_events.png`_

_Grafik çıktısı: `data_drive/outputs/residual_vs30_six_events.png`_

## 3. Türkiye Mw ≥ 6.0 — KOERI (18 deprem, 54 kayıt)

Fay: Mw ≥ 6.5 için GEM otomatik, daha küçükler nokta kaynak. PGV geometrik ortalama. QC-temiz (`qc_pass == True`): 53/54 (1 satır işaretli — `negative_snr`: 1).

| model | N | sapma | RMSE | MAE |
|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 54 | -2.36 | 2.45 | 2.36 |
| Allen 2012 · Rhyp | 54 | -0.61 | 0.89 | 0.77 |
| Allen 2012 · Rrup | 54 | -0.57 | 0.89 | 0.78 |
| Bayrak 2019 · R3 | 54 | -1.63 | 1.91 | 1.73 |
| Kale 2015 → WGRW12 | 54 | -0.21 | 0.68 | 0.57 |
| Kale 2015 → Bilal & Askan 2014 | 54 | +0.14 | 0.89 | 0.72 |
| Akkar 2014 → WGRW12 | 54 | -0.23 | 0.67 | 0.55 |
| Akkar 2014 → Bilal & Askan 2014 | 54 | +0.14 | 0.95 | 0.75 |
| Mantık ağacı (ortalama) | 54 | -0.50 | 0.82 | 0.70 |
| Mantık ağacı (medyan) | 54 | -0.47 | 0.79 | 0.68 |

### Ham vs QC-temiz (`qc_pass == True`)

| model | N_ham | RMSE_ham | N_qc | RMSE_qc | delta_RMSE |
|---|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 54 | 2.454 | 53 | 2.471 | +0.016 |
| Allen 2012 · Rhyp | 54 | 0.893 | 53 | 0.899 | +0.007 |
| Allen 2012 · Rrup | 54 | 0.891 | 53 | 0.898 | +0.007 |
| Bayrak 2019 · R3 | 54 | 1.914 | 53 | 1.931 | +0.017 |
| Kale 2015 → WGRW12 | 54 | 0.682 | 53 | 0.687 | +0.005 |
| Kale 2015 → Bilal & Askan 2014 | 54 | 0.892 | 53 | 0.896 | +0.004 |
| Akkar 2014 → WGRW12 | 54 | 0.670 | 53 | 0.676 | +0.005 |
| Akkar 2014 → Bilal & Askan 2014 | 54 | 0.949 | 53 | 0.952 | +0.003 |
| Mantık ağacı (ortalama) | 54 | 0.823 | 53 | 0.830 | +0.008 |
| Mantık ağacı (medyan) | 54 | 0.794 | 53 | 0.801 | +0.007 |

_Grafik çıktısı: `data_drive/outputs/residual_distance_m6.png`_

_Grafik çıktısı: `data_drive/outputs/obs_vs_pred_m6.png`_

## 4. Tüm KOERI kayıtları (332 deprem, 949 kayıt)

QC-temiz (`qc_pass == True`): 924/949 (25 satır işaretli — `non_crustal_depth`: 18, `negative_snr`: 6, `non_crustal_depth;negative_snr`: 1).

| model | N | sapma | RMSE | MAE |
|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 949 | -2.64 | 2.69 | 2.64 |
| Allen 2012 · Rhyp | 949 | -0.59 | 0.77 | 0.65 |
| Allen 2012 · Rrup | 949 | -1.22 | 1.32 | 1.23 |
| Bayrak 2019 · R3 | 914 | -2.49 | 2.57 | 2.50 |
| Kale 2015 → WGRW12 | 949 | -0.42 | 0.67 | 0.57 |
| Kale 2015 → Bilal & Askan 2014 | 949 | +0.66 | 0.96 | 0.71 |
| Akkar 2014 → WGRW12 | 949 | -0.42 | 0.66 | 0.55 |
| Akkar 2014 → Bilal & Askan 2014 | 949 | +0.62 | 0.93 | 0.68 |
| Mantık ağacı (ortalama) | 949 | -0.65 | 0.81 | 0.71 |
| Mantık ağacı (medyan) | 949 | -0.51 | 0.69 | 0.59 |

### Ham vs QC-temiz (`qc_pass == True`)

| model | N_ham | RMSE_ham | N_qc | RMSE_qc | delta_RMSE |
|---|---|---|---|---|---|
| Eski formül (doğrulanmamış) | 949 | 2.694 | 924 | 2.704 | +0.010 |
| Allen 2012 · Rhyp | 949 | 0.772 | 924 | 0.778 | +0.006 |
| Allen 2012 · Rrup | 949 | 1.317 | 924 | 1.327 | +0.009 |
| Bayrak 2019 · R3 | 914 | 2.567 | 908 | 2.568 | +0.001 |
| Kale 2015 → WGRW12 | 949 | 0.674 | 924 | 0.669 | -0.005 |
| Kale 2015 → Bilal & Askan 2014 | 949 | 0.965 | 924 | 0.953 | -0.012 |
| Akkar 2014 → WGRW12 | 949 | 0.655 | 924 | 0.650 | -0.005 |
| Akkar 2014 → Bilal & Askan 2014 | 949 | 0.930 | 924 | 0.920 | -0.011 |
| Mantık ağacı (ortalama) | 949 | 0.808 | 924 | 0.813 | +0.005 |
| Mantık ağacı (medyan) | 949 | 0.692 | 924 | 0.695 | +0.004 |

_Grafik çıktısı: `data_drive/outputs/residual_distance_koeri_all.png`_

_Grafik çıktısı: `data_drive/outputs/residual_vs30_koeri_all.png`_

## 5. Ham vs QC-temiz Özeti (Mantık Ağacı)

| küme | model | N_ham | RMSE_ham | N_qc | RMSE_qc | delta_RMSE |
|---|---|---|---|---|---|---|
| Kahramanmaraş 2023 | Mantık ağacı (ortalama) | 583 | 0.883 | 583 | 0.883 | +0.000 |
| Kahramanmaraş 2023 | Mantık ağacı (medyan) | 583 | 0.888 | 583 | 0.888 | +0.000 |
| Altı büyük deprem | Mantık ağacı (ortalama) | 1324 | 0.915 | 1316 | 0.913 | -0.002 |
| Altı büyük deprem | Mantık ağacı (medyan) | 1324 | 0.920 | 1316 | 0.918 | -0.002 |
| KOERI Mw ≥ 6.0 | Mantık ağacı (ortalama) | 54 | 0.823 | 53 | 0.830 | +0.008 |
| KOERI Mw ≥ 6.0 | Mantık ağacı (medyan) | 54 | 0.794 | 53 | 0.801 | +0.007 |
| Tüm KOERI | Mantık ağacı (ortalama) | 949 | 0.808 | 924 | 0.813 | +0.005 |
| Tüm KOERI | Mantık ağacı (medyan) | 949 | 0.692 | 924 | 0.695 | +0.004 |

## 6. Duyarlılık: enstrümantal gözlemin GMICE seçimi

Enstrümantal 'gözlem' de bir dönüşüm denklemine bağlıdır. Aynı PGV kayıtları WGRW12 ve
Bilal & Askan 2014 ile MMI'ya çevrildiğinde metrikler aşağıdaki gibi değişir.

| küme | model | gözlem_GMICE | N | sapma | RMSE |
|---|---|---|---|---|---|
| Altı deprem (enstrümantal) | Allen 2012 · Rrup | WGRW12 | 550 | +0.09 | 0.85 |
| Altı deprem (enstrümantal) | Allen 2012 · Rrup | Bilal & Askan | 550 | +0.34 | 1.60 |
| Altı deprem (enstrümantal) | Kale 2015 → WGRW12 | WGRW12 | 550 | +0.31 | 0.89 |
| Altı deprem (enstrümantal) | Kale 2015 → WGRW12 | Bilal & Askan | 550 | +0.55 | 1.69 |
| Altı deprem (enstrümantal) | Kale 2015 → Bilal & Askan 2014 | WGRW12 | 550 | +0.18 | 1.10 |
| Altı deprem (enstrümantal) | Kale 2015 → Bilal & Askan 2014 | Bilal & Askan | 550 | +0.43 | 1.38 |
| Altı deprem (enstrümantal) | Mantık ağacı (ortalama) | WGRW12 | 550 | +0.18 | 0.85 |
| Altı deprem (enstrümantal) | Mantık ağacı (ortalama) | Bilal & Askan | 550 | +0.43 | 1.54 |
| Altı deprem (enstrümantal) | Mantık ağacı (medyan) | WGRW12 | 550 | +0.17 | 0.85 |
| Altı deprem (enstrümantal) | Mantık ağacı (medyan) | Bilal & Askan | 550 | +0.42 | 1.56 |
| KOERI Mw ≥ 6 | Allen 2012 · Rrup | WGRW12 | 54 | -0.57 | 0.89 |
| KOERI Mw ≥ 6 | Allen 2012 · Rrup | Bilal & Askan | 54 | -1.08 | 1.92 |
| KOERI Mw ≥ 6 | Kale 2015 → WGRW12 | WGRW12 | 54 | -0.21 | 0.68 |
| KOERI Mw ≥ 6 | Kale 2015 → WGRW12 | Bilal & Askan | 54 | -0.73 | 1.76 |
| KOERI Mw ≥ 6 | Kale 2015 → Bilal & Askan 2014 | WGRW12 | 54 | +0.14 | 0.89 |
| KOERI Mw ≥ 6 | Kale 2015 → Bilal & Askan 2014 | Bilal & Askan | 54 | -0.37 | 1.20 |
| KOERI Mw ≥ 6 | Mantık ağacı (ortalama) | WGRW12 | 54 | -0.50 | 0.82 |
| KOERI Mw ≥ 6 | Mantık ağacı (ortalama) | Bilal & Askan | 54 | -1.02 | 1.82 |
| KOERI Mw ≥ 6 | Mantık ağacı (medyan) | WGRW12 | 54 | -0.47 | 0.79 |
| KOERI Mw ≥ 6 | Mantık ağacı (medyan) | Bilal & Askan | 54 | -0.98 | 1.80 |

## 7. Olasılıksal kalibrasyon metrikleri

Karışım dağılımı (`LogicTree`) için %68 kapsam (`obs_mmi ∈ [lt_p16, lt_p84]`), kapalı-form Normal karışım
CRPS, NLL, PIT uniformluk özeti (ideal: ortalama `0.50`, std `0.289`) ve sınıf-sınırı tutarlı Brier skorları
(`p_ge_7` eşik `6.5`, `p_ge_8` eşik `7.5`).

| küme | model | N | coverage_68 | crps | nll | pit_mean | pit_std | brier_ge_7 | brier_ge_8 |
|---|---|---|---|---|---|---|---|---|---|
| Kahramanmaraş 2023 | Mantık ağacı (varsayılan, 4 dal) | 583 | 0.724 | 0.500 | 1.306 | 0.537 | 0.275 | 0.059 | 0.038 |
| Kahramanmaraş 2023 | Mantık ağacı (çoklu GMPE, 6 dal) | 583 | 0.736 | 0.507 | 1.326 | 0.515 | 0.272 | 0.059 | 0.038 |
| Altı büyük deprem | Mantık ağacı (varsayılan, 4 dal) | 1324 | 0.713 | 0.518 | 1.343 | 0.470 | 0.279 | 0.071 | 0.041 |
| Altı büyük deprem | Mantık ağacı (çoklu GMPE, 6 dal) | 1324 | 0.720 | 0.525 | 1.361 | 0.454 | 0.274 | 0.070 | 0.041 |
| KOERI Mw ≥ 6.0 | Mantık ağacı (varsayılan, 4 dal) | 54 | 0.870 | 0.475 | 1.295 | 0.361 | 0.199 | 0.040 | 0.008 |
| KOERI Mw ≥ 6.0 | Mantık ağacı (çoklu GMPE, 6 dal) | 54 | 0.889 | 0.476 | 1.303 | 0.360 | 0.194 | 0.041 | 0.009 |
| Tüm KOERI | Mantık ağacı (varsayılan, 4 dal) | 949 | 0.929 | 0.451 | 1.227 | 0.338 | 0.143 | 0.005 | 0.001 |
| Tüm KOERI | Mantık ağacı (çoklu GMPE, 6 dal) | 949 | 0.932 | 0.451 | 1.223 | 0.336 | 0.142 | 0.005 | 0.001 |

## 8. Döngüselsiz ln(PGV) GMPE doğrulaması ve δB_e / δW_es ayrıştırması

Enstrümantal PGV gözlemleri (`pgv_cms > 0`) için GMICE çevrimi olmadan doğrudan `ln(PGV)` uzayında
GMPE doğrulaması ve REML olay-arası (`τ_emp`) / olay-içi (`φ_emp`) artık ayrıştırması.

| küme | gmpe | N | n_events | bias_ln | reml_bias_ln | rmse_ln | tau_emp | phi_emp | sigma_emp | tau_model | phi_model | sigma_model | coverage_68_ln |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Kahramanmaraş 2023 | Kale vd. 2015 (Türkiye) | 335 | 2 | +0.505 | +0.531 | 0.791 | 0.080 | 0.608 | 0.613 | 0.297 | 0.481 | 0.565 | 0.442 |
| Kahramanmaraş 2023 | Akkar vd. 2014 (ASB14, Rjb) | 335 | 2 | +0.342 | +0.379 | 0.725 | 0.106 | 0.637 | 0.645 | 0.331 | 0.601 | 0.687 | 0.648 |
| Altı büyük deprem | Kale vd. 2015 (Türkiye) | 550 | 6 | +0.252 | +0.145 | 0.790 | 0.417 | 0.664 | 0.784 | 0.297 | 0.481 | 0.565 | 0.473 |
| Altı büyük deprem | Akkar vd. 2014 (ASB14, Rjb) | 550 | 6 | +0.107 | +0.022 | 0.758 | 0.381 | 0.679 | 0.779 | 0.331 | 0.601 | 0.687 | 0.636 |
| KOERI Mw ≥ 6.0 | Kale vd. 2015 (Türkiye) | 54 | 18 | -0.328 | -0.295 | 0.823 | 0.584 | 0.519 | 0.781 | 0.325 | 0.526 | 0.618 | 0.500 |
| KOERI Mw ≥ 6.0 | Akkar vd. 2014 (ASB14, Rjb) | 54 | 18 | -0.321 | -0.284 | 0.794 | 0.541 | 0.526 | 0.754 | 0.331 | 0.601 | 0.687 | 0.611 |
| Tüm KOERI | Kale vd. 2015 (Türkiye) | 949 | 332 | -0.723 | -0.651 | 1.115 | 0.643 | 0.565 | 0.856 | 0.359 | 0.582 | 0.684 | 0.406 |
| Tüm KOERI | Akkar vd. 2014 (ASB14, Rjb) | 949 | 332 | -0.719 | -0.658 | 1.084 | 0.589 | 0.565 | 0.816 | 0.331 | 0.601 | 0.687 | 0.425 |

## Sınırlamalar

- ShakeMap istasyon PGV'leri büyük yatay bileşendir; Kale 2015 ve Akkar 2014 geometrik ortalama verir (≈0,1–0,3 MMI).
- Makrosismik saha şiddetleri ShakeMap'teki haliyle kullanıldı (1999 depremlerinin gözlenen
  şiddetleri, Sisam 2020 için EMSC); ölçek dönüşümü uygulanmadı.
- Düzce 1999 için USGS FFM yok ve ShakeMap Atlas fayı 5 km'lik tek parça; GEM otomatik fay kullanıldı.
- Albayrak vd. (2024) saha haritası ve TADAS tabloları dahil değildir (`data/raw/<event_id>/`).
- KOERI veri setinin PGA'ları kaynak belgesine göre Akkar vd. (2014)'e kıyasla log10'da ~0,24 düşüktür.
- Bayrak 2019, MMI ≥ 4 ve Mw ≥ 4.5, 3 ≤ h ≤ 80 km için türetilmiştir; derinlik dışı kayıtlarda NaN döndürür ve mantık ağacı kalan dalları yeniden normalize eder.
