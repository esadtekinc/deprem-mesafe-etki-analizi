# Değişiklik Günlüğü (CHANGELOG)

Bu dosya, proje üzerindeki `0.2.0` kod kalitesi, fiziksel doğruluk, performans, güvenlik ve test iyileştirmelerini özetler.

## [0.2.0] - 2026-12-13

### Öne Çıkan Düzeltmeler ve Yeni Özellikler

#### Çekirdek Fizik, Geometri ve GMPE (`mmi_mapper/`)
- **Sürüm ve Bağımlılık Yönetimi (`mmi_mapper/__init__.py`, `pyproject.toml`)**: Paket sürümü `0.2.0` olarak senkronize edildi. OpenQuake çalışma zamanı bağımlılıkları `pyproject.toml` içinde `[project.optional-dependencies]` altında `oq` grubuna taşındı, `dev` bağımlılıkları güncellendi (`requirements.txt` CI uyumluluğu için korundu).
- **Koordinat ve Ölçek Doğrulamaları (`mmi_mapper/coords.py`, `mmi_mapper/scale.py`)**: DMS dakika/saniye `< 60` ve koordinat aralık doğrulamaları, `validate_latlon` ve sonlu kayan nokta korumaları eklendi; `haversine_km` içinde `np.clip` uygulandı. `to_roman` ve `describe` fonksiyonlarında `None`, `bool`, `NaN`, `float32(nan)` ve `inf` girdileri güvenli biçimde ele alındı.
- **Kırılma ve FFM Fizik Düzeltmeleri (`mmi_mapper/rupture.py`)**:
  - `normalize_rake` (`[-180, 180]`) eklendi; FFM faylarında kayma ağırlıklı dairesel ortalama eğim açısı (`_ffm_mean_rake`) çıkarımı ve FFM toplam alan üzerinden `rup.width` hesabı düzeltildi (ör. Kocaeli 1999 `usp0009d4z`: FFM toplam genişlik `4.80 km → ~33.60 km`; Sisam 2020 `us7000c7y0`: FFM toplam genişlik `2.50 km → ~24.98 km`, `rake = -89.47°`).
  - `thingbaijam2017` ölçekleme ilişkisi saf Python ile uygulandı (OpenQuake bağımlılığı olmadan).
  - `trace_lonlat()` içinde sığ satır filtrelemesi, `dip in (0, 90]` koruması, `build_rupture` içinde `rake=rake` aktarımı, `load_gem_faults` için LRU önbelleği (salt-okunur `coords`) eklendi ve `Rupture.distances()` Shapely 2.0 ile vektörel hale getirildi.
- **GMPE, Mantık Ağacı ve Belirsizlik (`mmi_mapper/gmpe.py`, `mmi_mapper/model.py`, `mmi_mapper/uncertainty.py`, `mmi_mapper/benchmark.py`)**: `has_openquake()`, `_get_gsim` önbelleği, `_ctx` içinde `normalize_rake`, `rupture_kw` aktarımı ve OpenQuake yokluğunda `RuntimeWarning` ile zarif geri dönüş eklendi. Boş DataFrame ve sıfır ağırlık durumları `uncertainty.py` içinde koruma altına alındı; `predict_for_observations` içine `tree=None` varsayılanı eklendi.
- **Hibrit ML Modülü (`mmi_mapper/ml.py`)**: `DEFAULT_MODEL_PATH`, `_require_fitted`, `Booster` uyumlu `save()`, önbellekli `load_default_model()` ve `predict_scenario_ml()` eklendi.

#### Mekânsal Veri, ETL ve Güvenlik (`site.py`, `exposure.py`, `events.py`, `observations.py`, `scripts/`)
- **Vektörel Vs30 Örneklemesi (`mmi_mapper/site.py`)**: `sample_vs30_raster` önbellekli ters afin indeksleme ve `>64 MB` rasterlar için pencereli geri dönüş ile vektörleştirildi; boş dizi ve sonlu sayı korumaları (`NaN`/`inf` dönüşüm uyarılarını engelleyecek şekilde) eklendi.
- **Maruziyet ve Nüfus Analizi (`mmi_mapper/exposure.py`)**: `_cached_geonames()` önbelleği eklendi; `raster_points` CRS yeniden projeksiyonu, `floor`/`ceil` ile tam sayıya yuvarlanmış `Window` ve ters dönüşüm sonrası sınır filtresiyle sağlamlaştırıldı; açık deniz gibi boş yerleşim pencereleri için sıfır nüfus döndürülmesi sağlandı.
- **Olay ve Gözlem Verileri (`mmi_mapper/events.py`, `mmi_mapper/observations.py`)**: `load_events` ve `usgs_observations` önbellekli kopya döndürecek şekilde güncellendi; UTF-8 dosya okuma, boş geometri ve eksik sütun korumaları, `load_shakemap_stations` içinde `bool`/`NaN` PGV filtresi ile boş durumda şema koruyan DataFrame dönüşü ve `vs30_from_stationlist` içinde öbek-vektörel örnekleme uygulandı.
- **İndirme ve Figür Güvenliği (`scripts/download_data.py`, `scripts/make_figures.py`, `notebooks/kahramanmaras_demo.ipynb`)**: `validate_event_id`, `validate_https_url` (`https://` ve `*.usgs.gov`), `is_relative_to` yol güvenliği ve `download_vs30` için atomik `.part` indirme eklendi. `make_figures.py` ve demo not defterinde çakışan 4 KOERI istasyonu (`CMRD`, `KHMN`, `KRTS`, `TUNC`) tekilleştirildi.

#### Haritalama, CLI ve Streamlit Arayüzü (`mapping.py`, `cli.py`, `app/streamlit_app.py`)
- **Haritalama (`mmi_mapper/mapping.py`)**: Tüm dış metinlere `html.escape()` uygulandı, `"nan:"` ipucu ön eki gizlendi ve isteğe bağlı `"hybrid_ml"` katmanı eklendi.
- **CLI (`mmi_mapper/cli.py`)**: `--include-ml` bayrağı, `_parse_sites`, `--mag`/`--depth`/`--vs30`/`--rake` sonlu/aralık kontrolleri ve `ValueError` durumunda `stderr`'e mesaj yazarak `SystemExit(2)` çıkışı eklendi.
- **Streamlit Arayüzü (`app/streamlit_app.py`)**: `show_ml` onay kutusu eklendi, `benchmark.predict_for_observations` yeniden kullanıldı, `@st.cache_data` ile `render_map_html(...)` önbelleklendi, radio bileşeni anahtarı `f"geo_{eid}_{int(has_usgs_fault)}"` olarak düzeltildi; Sekme 2'de boş `places` ve Sekme 3'te `k in d` kontrolleri eklendi.

#### Doğrulama, Çıktı Senkronizasyonu ve Testler (`results/`, `tests/`)
- FFM `rake` normalizasyonu ve genişlik düzeltmeleri sonrası `scripts/run_benchmark.py`, `scripts/make_figures.py` ve `notebooks/kahramanmaras_demo.ipynb` yeniden çalıştırılarak `results/` tabloları ve grafikleri güncellendi:
  - 6 olay özeti (`N=1324`):
    - `Kale 2015 → WGRW12`: `sapma=+0.056`, `RMSE=0.983`, `MAE=0.790`, `std=0.982`
    - `Kale 2015 → Bilal & Askan 2014`: `sapma=+0.008`, `RMSE=1.075`
    - `Mantık ağacı (ortalama)`: `sapma=-0.065`, `RMSE=0.915`, `MAE=0.735`, `std=0.913`
  - Sisam / İzmir 2020 (`us7000c7y0`): Mantık ağacı `RMSE` `0.871 → 0.828` (`0.83`).
- Test paketi `tests/test_site_and_scale.py` ve `tests/test_security_and_cli.py` eklenerek 31 testten **61 teste** çıkarıldı (`pytest -v` ile `61 passed`, `13.38 sn`).

---

### Canlı Performans Profili (Kahramanmaraş Mw 7.8)

| İşlem / Bileşen | Önceki Süre | Güncel Süre | Doğrulama Notu |
|---|---:|---:|---|
| `sample_vs30_raster` (`2.5°`, `0.05°`, `N = 13.231`) | `708.0 ms` | **`1.1 ms`** | `max_diff = 0.00e+00` |
| `sample_vs30_raster` (`4.0°`, `0.025°`, `N = 133.857`) | `4.471,5–6.904,6 ms` | **`5.8 ms` (önbellekli) / `73.9 ms` (soğuk)** | `max_diff = 0.00e+00`, `same_nan = True` |
| `Rupture.distances` (`us6000jllz` ShakeMap `dip = 90°`, `N = 13.231`) | `1.377,3 ms` | **`101.5 ms`** | Vektörel Shapely `rjb` `max_diff = 0.00e+00` |
| `layered_map` + HTML render (`2.5°`, `0.05°`) | `737.5 ms` (`629.1 KB`) | **`~0 ms` (önbellek isabeti)** | Streamlit Sekme 3 `@st.cache_data` |
| Tüm test paketi (`pytest -v`) | `80.07 sn` (31 test, soğuk ilk koşum) | **`13.38 sn` (61 test)** | `61 passed, 0 failed, 0 skipped` |

---

### Kalan 3 Düşük Öncelikli Teknik Borç

1. **Eğimli Faylarda (`dip != 90°`) 3B `Rrup` Ağ Döngüsü (`mmi_mapper/rupture.py`)**: GEM (`dip = 80°`) gibi eğimli faylarda `rrup` hesabı `_mesh()` nokta bulutu üzerinde dilimli mesafe döngüsüyle çalışmaktadır (`13.231` noktada `1.275,8 ms`, `133.857` noktada `12.808,3 ms`); ayrıca `dip = 90°` kestirmesi tüm düşey dörtgenlerin aynı `self.ztor` üst derinliğini paylaştığını varsayar.
2. **İndirme Betiği HTTP Yönlendirme ve Çoklu Dosya Staging'i (`scripts/download_data.py`)**: `urlopen` başlangıç URL'sini `https://` ve `*.usgs.gov` olarak doğrular ancak olası HTTP yönlendirme (`30x redirect`) hedeflerini yeniden doğrulamaz; `download_usgs` birden çok ürünü tek bir staging klasörü yerine sırayla yazar.
3. **Küçük İstatistik / Önbellek Kenar Durumları (`mmi_mapper/uncertainty.py`, `mmi_mapper/ml.py`)**: `mixture_quantile` girdi dizilerinde `NaN` varken erken çıkmadan 60 bisection iterasyonunu tamamlar; `load_default_model()` önbellekli tek `ResidualModel` örneğini doğrudan döndürür (mevcut salt-okunur çağrıcılar için güvenlidir).

---

### Yukarı Akış (Upstream) PR Özeti (`Memreu/deprem-mesafe-etki-analizi`)

Aşağıdaki özeti `Memreu/deprem-mesafe-etki-analizi` deposuna PR açarken doğrudan kullanabilirsiniz:

```markdown
## Özet
Bu PR; FFM kırılma geometrisi/rake hesaplamalarındaki fiziksel hataları düzeltir, vektörel `Vs30` ve `Rjb` hesaplamalarıyla harita ve arayüz performansını hızlandırır, CLI/Streamlit üzerinden isteğe bağlı hibrit ML tahminini (`--include-ml`) kullanıma sunar ve girdi/indirme güvenliği ile test kapsamını (31 → 61 test) güçlendirir.

## Öne Çıkan Değişiklikler
- **Kırılma ve FFM Fizik Düzeltmeleri (`mmi_mapper/rupture.py`)**: Kayma ağırlıklı dairesel ortalama `rake` çıkarımı (`_ffm_mean_rake`), `normalize_rake` (`[-180, 180]`), FFM toplam alan tabanlı `rup.width` düzeltmesi, saf Python `thingbaijam2017` ve Shapely 2.0 vektörel `Rupture.distances()`.
- **Performans İyileştirmeleri (`site.py`, `exposure.py`, `app/streamlit_app.py`)**: Ters afin indekslemeli vektörel `sample_vs30_raster` (`13.231` noktada `708.0 ms → 1.1 ms`, `max_diff = 0.00e+00`), önbellekli GEM/GeoNames/olay yükleyicileri ve `@st.cache_data` ile `render_map_html` önbelleklemesi.
- **Hibrit ML & Arayüz (`mmi_mapper/ml.py`, `mmi_mapper/cli.py`, `mmi_mapper/mapping.py`, `app/streamlit_app.py`)**: `--include-ml` CLI seçeneği, Streamlit `show_ml` katmanı, `html.escape()` XSS koruması ve katı CLI/koordinat aralık doğrulamaları.
- **Güvenlik & ETL (`scripts/download_data.py`, `mmi_mapper/observations.py`, `scripts/make_figures.py`)**: `https://` + `*.usgs.gov` alan adı ve olay kimliği doğrulaması, atomik `.part` indirme, PGV `bool`/`NaN` koruması ve çakışan 4 KOERI istasyonunun (`CMRD`, `KHMN`, `KRTS`, `TUNC`) tekilleştirilmesi.
- **Senkronizasyon & Testler (`results/`, `notebooks/`, `tests/`)**: 6 olaylık kıyaslama ve şekiller yeniden üretildi (Mantık ağacı `RMSE=0.915`, Sisam `us7000c7y0` `RMSE 0.871 → 0.828`); test sayısı 31'den 61'e çıkarıldı.

## Doğrulama
- `pytest -v`: `61 passed` (`13.38 sn`)
- `python -m mmi_mapper --event us6000jllz --site 37.5753,36.9228 --include-ml --html "" --no-browser`: çıkış kodu `0`
```
