# Mantık ağacı ve belirsizlik

## 1. Varsayılan 4 dallı mantık ağacı (`LogicTree()`)

| Dal | Nokta kaynak (`finite=False`) | Sonlu fay (`finite=True`, normalize) | Gerekçe |
|---|---|---|---|
| Allen vd. 2012 · `Rrup` / `Rhyp` | 0.30 (`allen2012_rhyp`) | 0.353 (`allen2012_rrup`) | Küresel aktif kabuk IPE'si; uzaklığa bağlı yayımlanmış σ. Nokta kaynaklarda otomatik olarak hiposantral `allen2012_rhyp` sürümü seçilir |
| Kale vd. 2015 → Worden vd. 2012 | 0.30 | 0.353 | Türkiye GMPE'si (`KaleEtAl2015Turkey`), zemin (Vs30) terimi içerir; WGRW12 ShakeMap'in varsayılan GMICE'sidir |
| Kale vd. 2015 → Bilal & Askan 2014 | 0.20 | 0.235 | Türkiye GMPE'si + Türkiye GMICE'si; σ_GMICE birincil kaynaktan doğrulanamadığı için (0.63 varsayımı) daha düşük ağırlık |
| Bayrak vd. 2019 · R3 | 0.20 | 0.059 | Türkiye IPE'si (3 ≤ h ≤ 80 km); episantral uzaklık kullandığı için sonlu faylarda 0.05'e indirilir. Derinlik dışı kayıtlarda `NaN` döner ve kalan dallar satır bazında yeniden normalize edilir |

## 2. Opsiyonel 6 dallı çoklu-GMPE mantık ağacı (`LogicTree.multi_gmpe()`)

Varsayılan 4 dalda GMPE+GMICE toplam ağırlığının tamamı (%50 nokta kaynak / %58.8 sonlu fay) tek bir GMPE'den (`KaleEtAl2015Turkey`) gelir. Bu tek-GMPE çift sayımını kırmak için `mmi_mapper.uncertainty.LogicTree.multi_gmpe()` ön ayarı, GMPE ağırlığını iki Türkiye/sığ kabuksal uyumlu OpenQuake GMPE'si (`KaleEtAl2015Turkey` ve `AkkarEtAlRjb2014` [ASB14]) arasında eşit böler:

| Dal | Nokta kaynak (`finite=False`) | Sonlu fay (`finite=True`, normalize) |
|---|---|---|
| Allen vd. 2012 · `Rrup` / `Rhyp` | 0.30 | 0.353 |
| Kale vd. 2015 → Worden vd. 2012 | 0.15 | 0.176 |
| Kale vd. 2015 → Bilal & Askan 2014 | 0.10 | 0.118 |
| Akkar vd. 2014 (ASB14) → Worden vd. 2012 | 0.15 | 0.176 |
| Akkar vd. 2014 (ASB14) → Bilal & Askan 2014 | 0.10 | 0.118 |
| Bayrak vd. 2019 · R3 | 0.20 | 0.059 |

Ek olarak `mmi_mapper.gmpe` içinde `BooreEtAl2014` / `BooreEtAl2014LowQ` (`boore2014_pgv`) de desteklenir. Tüm ağırlıklar uzman yargısıdır ve `LogicTree(weights=...)` ile özelleştirilebilir.

## 3. Belirsizlik yayılımı ve hesap

Her dal bir noktada MMI ~ N(μᵢ, σᵢ) normal dağılımı üretir:

* **IPE'ler:** σ doğrudan makaleden alınır (Allen 2012 uzaklığa bağlı; Bayrak 2019 sabit σY).
* **GMPE → GMICE (21 noktalı Gauss–Hermite tümlemesi, `gmice.propagate_gmice_gh`):**
  $Y = \ln(\text{PGV}) \sim \mathcal{N}(\mu_{\ln\text{PGV}}, \sigma_{\ln\text{PGV}}^2)$ iken kırpılmış GMICE dönüşümü $g(Y)$ için beklenen değer $\mu_{\text{MMI}} = \mathbb{E}[g(Y)]$ ve toplam standart sapma $\sigma_{\text{MMI}} = \sqrt{\operatorname{Var}(g(Y)) + \sigma_{\text{GMICE}}^2}$ hesaplanır.
  Bu yöntem, 1. derece Delta yaklaşımının (`chain_sigma`) `WGRW12` `log10(PGV) = 0.53` bükümündeki +%37.6–47.8 σ sıçramasını ve `Bilal & Askan 2014` kırpılmış düz bölgesindeki (`PGV < 0.412 cm/s`) yapay σ şişmesini ortadan kaldırır (düz kırpılmış bölgede $\operatorname{Var}(g(Y)) \to 0 \Rightarrow \sigma_{\text{MMI}} \to \sigma_{\text{GMICE}}$).
* **$\tau / \phi$ ayrıştırması:** OpenQuake'in döndürdüğü olay-arası ($\tau$) ve olay-içi ($\phi$) standart sapmalar korunur (`<gmpe>_ln_pgv`, `<gmpe>_sd_ln`, `<gmpe>_tau_ln`, `<gmpe>_phi_ln`) ve döngüselsiz $\ln(\text{PGV})$ benchmark'ında ampirik REML ($\hat{\tau}, \hat{\phi}$) ile karşılaştırılır.

Mantık ağacı dağılımı ağırlıklı Normal karışımdır: $F(x) = \sum_i w_i \Phi((x - \mu_i)/\sigma_i)$.

* **%16 / %50 / %84 (`lt_p16`, `lt_p50`, `lt_p84`) ve ortalama (`lt_mean`):** $F(x) = p$ denkleminin vektörel sayısal çözümü; fiziksel `[1.0, 10.0]` MMI aralığına kırpılır.
* **Sınıf aşma olasılıkları (`p_ge_7`, `p_ge_8`):** `scale.py` ve `exposure.py` (`PAGER_BINS`) sınıf alt sınırlarıyla tutarlıdır: tam sayı $k$ sınıfı $[k - 0.5, k + 0.5)$ aralığına karşılık geldiğinden `p_ge_7 = P(MMI ≥ 6.5)` ve `p_ge_8 = P(MMI ≥ 7.5)` hesaplanır.
* **Olasılıksal kalibrasyon (`mmi_mapper.benchmark`):** %68 kapsam oranı (`obs_mmi ∈ [lt_p16, lt_p84]`), kapalı-form Normal karışım CRPS (Grimit vd. 2006), NLL, PIT ($F_{\text{mix}}(y)$) uniformluk özeti ve `6.5` / `7.5` eşikli Brier skorları raporlanır (`results/calibration_metrics.csv`, `results/pgv_gmpe_metrics.csv`).

## 4. Sınırlamalar

* Uzamsal korelasyon modellenmez; her nokta bağımsız değerlendirilir. Bölgesel toplamlar (ör. etkilenen nüfus)
  medyan ve çeyreklik haritalarından ayrı ayrı hesaplanır, birleşik dağılım değildir.
* Kale 2015 ve Akkar 2014 geometrik ortalama PGV verir; ShakeMap istasyonları büyük yatay bileşendir (≈0,1–0,3 MMI sistematik fark).
