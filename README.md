# Hücre Sayımı Laboratuvarı

Cell Tracking Challenge `Fluo-N2DH-GOWT1` mikroskopi dizileri üzerinde klasik görüntü işleme yöntemleriyle hücre segmentasyonu ve sayımı için etkileşimli bir deney uygulaması.

GitHub deposu: [ishikis/Proje-ImageProcessing](https://github.com/ishikis/Proje-ImageProcessing).

## Gereksinimler ve başlatma

Python 3.10 veya üzeri ve bu depodaki `requirements.txt` gerekir. Cell Tracking Challenge TIFF dosyaları LZW sıkıştırmalı olduğundan `imagecodecs` de yüklenir.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Notebook akışı için Jupyter kurulu bir ortamda proje kökünden `main.ipynb` dosyasını açın. İlk kod hücresinde veri kümesi yolu denetlenir; kare seçimi hücresinde öğrenci numarasının son beş hanesini girin. Test etiketlerini okuyan son hücre varsayılan olarak kapalıdır.

Veri setini [Cell Tracking Challenge](https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip) adresinden indirin ve `Fluo-N2DH-GOWT1` klasörünü proje köküne açın. Başka konumdaysa uygulamanın kenar çubuğundan veri klasörünü seçin. Orijinal görüntüler ve etiketler GitHub'a eklenmemelidir.

Bu çalışmadaki seçim seed’i `29027`’dir (öğrenci numarasının son beş hanesi + 2026). Doğrulamada seçilen nihai pipeline `B_gaussian_open` yapılandırmasıdır: p1–p99.7 percentile kontrastı, Gaussian 3×3, parlak ön plan için Otsu eşiği, opening 3×3 ve 20 piksel minimum bileşen alanı. Tam parametreler `results/final_pipeline.json` dosyasındadır.

## Uygulama akışı

1. **Tek kare analizi:** Sequence 01 karelerinde kontrast yüzdelikleri, gamma, ölçekleme, Gaussian/median/keskinleştirme, histogram eşitleme/CLAHE, sabit/Otsu/adaptif eşik, parlak/koyu ön plan, erosion/dilation/opening/closing ve iki morfoloji işleminin sırasını ayarlayın. Görüntüyü, maskeyi, bileşenleri ve histogramları karşılaştırın.
2. **Deneyler ve veri seçimi:** Öğrenci numarasının son beş hanesini girin. Seed, bu sayının 2026 ile toplamıdır. Deterministik seçim `selected_frames.csv` dosyasına yazılır: Sequence 01'den 10 geliştirme ve 5 doğrulama karesi; Sequence 02'den aralarında en az beş kare olan üç adet beş karelik test bloğu. Standart düğme 19 kontrollü yoğunluk dönüşümü, filtre, eşikleme ve morfoloji konfigürasyonunu geliştirme görüntülerinde çalıştırır.
3. **Doğrulama:** En az üç aday pipeline beş doğrulama karesinde MAE, RMSE, bias, tam doğru sayım oranı ve süreyle karşılaştırılır. En düşük MAE (eşitlikte RMSE, sonra süre) `final_pipeline.json` olarak kaydedilir.
4. **Kilitli test:** Önce sabitlenmiş pipeline ve baseline için 15 kör tahmin `test_predictions_locked.csv` içine, referans etiketleri okumadan kaydedilir. Bu kayıt GitHub'a ayrı bir commit olarak gönderildikten sonra test referanslarını açıp `test_results.csv` ve `test_metrics.csv` hesaplanır.
5. **Rapor:** Test değerlendirmesi sonrası `python report.py` ile zorunlu karşılaştırma şekilleri ve sekiz sayfalık `results/technical_report.pdf` üretilir. PDF ve görüntü içeren şekiller GitHub'a yüklenmemelidir; ödevin rapor teslimi için kullanılmalıdır.

## Deney sürümleri ve çıktılar

Her çalıştırma kendi zaman damgalı klasörüne `pipeline.json` ayar anlık görüntüsünü ve kare bazlı `results.csv` dosyasını yazar. Özet tablolar `experiments.csv`, `validation_results.csv`, `test_predictions_locked.csv`, `test_results.csv`, `test_metrics.csv`, `density_transform_comparison.csv`, `morphology_kernel_comparison.csv` ve `dataset_characteristics.csv` olarak `results/` içinde tutulur. Deneyler ekleme esaslıdır; yeni ayarlar önceki sürümlerin üzerine yazmaz. Test sonuçları üç ayrı blok için gerçek sayım, baseline ve nihai pipeline tahminlerini birlikte gösterir.

Tahmin sayısı, ikili maskenin pozitif bağlı bileşen sayısıdır; referans sayısı ise `01_GT/TRA` veya `02_GT/TRA` takip etiketlerindeki sıfırdan büyük farklı hücre kimliklerinin sayısıdır. Bu iki sayımın farklı olabileceğini sonuçları yorumlarken dikkate alın.

## Proje dosyaları

- `app.py`: Streamlit kullanıcı arayüzü ve geliştirme/doğrulama/kilitli test akışı.
- `main.ipynb`: Aynı pipeline fonksiyonlarını kullanan tekrarlanabilir notebook iş akışı.
- `pipeline.py`: TIFF okuma, klasik görüntü işleme, kare seçimi, metrikler ve deney sürümleme.
- `report.py`: Deney CSV'lerinden görselleri ve teknik PDF raporunu üretir.
- `tests/test_pipeline.py`: Sayım, ölçek/alan eşlemesi, metrik işaret yönü ve deterministik veri ayrımı testleri.
