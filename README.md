# MLP ile Sınıflandırma: EDA, Ön İşleme, Hiperparametre Optimizasyonu ve Nested Cross-Validation

Bu repository, Yapay Sinir Ağları dersinin yüksek lisans ara sınav projesi için hazırlanmıştır. Projede Bank Marketing veri setindeki (`bank-additional.csv`) müşterilerin vadeli mevduata abone olup olmayacağını (`y`) PyTorch ile kurduğum çok katmanlı algılayıcı (MLP) ile tahmin etmeye çalıştım. Altı manuel (M1–M6) ve altı otomatik (R1–R6, Random Search) adayı Nested Cross-Validation ile karşılaştırdım. Seçilen nihai modeli en başta ayırdığım bağımsız test kümesinde değerlendirdim.

## Veri seti

- **Kaynak:** UCI Machine Learning Repository – Bank Marketing, https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Kullanılan dosya:** Yalnızca `bank-additional.csv` (4.119 kayıt, 20 girdi ve `y` hedefi, ayırıcı `;`). `bank-additional-full.csv` kullanılmamıştır.
- **Atıf:** Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.
- Ham veriyi repository'ye eklemedim; her notebook veriyi çalışırken resmi UCI bağlantısından indiriyor.
- `duration` değişkenini tüm modellerden çıkardım. `unknown` değerlerini ayrı bir kategori olarak bıraktım, `pdays = 999` kodunu değiştirmedim ve hiçbir kaydı silmedim.

## Repository yapısı

| Dosya / klasör | İçerik |
|---|---|
| `01_eda.ipynb` | Veri indirme ve doğrulama, stratified %80 Development / %20 Test ayrımı, yalnızca Development üzerinde EDA ve hipotezler |
| `02_nested_cv.ipynb` | Fold-local ön işleme, referans modeller, PyTorch MLP, M1–M6 ve R1–R6 adayları, Nested CV (108 inner eğitim + 6 outer refit) |
| `03_final_test.ipynb` | Tüm Development üzerinde nihai seçim (36 eğitim), üç seed ile nihai model, kilitli test tahminleri, test metrikleri, bootstrap güven aralıkları ve hata analizi |
| `configs/` | Seed'ler, veri ayarları, eğitim ayarları, arama uzayı, manuel ve otomatik adaylar, seçim kuralı |
| `results/` | Veri bölünmesi, EDA tabloları, kat atamaları, eğitim kayıtları, arama ve outer CV sonuçları, nihai konfigürasyon, model dosyaları, kilitli tahminler ve test metrikleri |
| `figures/` | Rapordaki Şekil 1–7 ve EDA grafikleri |
| `requirements.txt` | Kullanılan Python paketleri ve sürümleri |
| `report.pdf` | Bilimsel teknik rapor |

**Ana sonuç dosyaları:** `results/dataset_split.csv`, `manual_search_results.csv`, `random_search_results.csv`, `outer_cv_results.csv`, `outer_cv_summary.csv`, `final_selection_results.csv`, `final_hyperparameters.json`, `test_predictions_locked.csv`, `test_metrics.csv`, `seed_stability_results.csv`

## Kurulum

**Google Colab:** Projeyi Colab'da çalıştırdım ve ek paket kurmadım; Colab'da hazır gelen paketler yeterli. Çalışma zamanı türünün CPU seçilmesi yeterli, çünkü kod GPU olsa bile tüm eğitimleri CPU'da yapıyor.

**Yerel ortam:** Python 3.13 ile şu adımlar izlenebilir:

```bash
git clone https://github.com/melikedyg/Uskudar_Uni_YapaySinirAglari_Midterm.git
cd Uskudar_Uni_YapaySinirAglari_Midterm
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Yerelde notebook'ları repository'nin ana klasöründen açmak gerekiyor, çünkü dosya yolları bu klasöre göre tanımlı.

## Çalıştırma sırası

Notebook'ların `01_eda.ipynb` → `02_nested_cv.ipynb` → `03_final_test.ipynb` sırasıyla çalıştırılması gerekiyor. Her biri "Run all" ile baştan sona çalışıyor.

- Colab'da her notebook önce bu repository'yi `/content` altına klonluyor ve önceki notebook'un `configs/` ile `results/` dosyalarını oradan okuyor. Bu yüzden elle dosya yüklemeye gerek yok. Notebook'lar sonunda ürettikleri `configs/`, `results/` ve `figures/` klasörlerini zip olarak indiriyor.
- `results/dataset_split.csv` varsa `01_eda.ipynb` yeni bir bölünme yapmıyor, yalnızca aynı bölünmenin elde edildiğini kontrol ediyor.
- 02 ve 03, `results/training_log_runs_*.csv` dosyalarında tamamlanmış görünen eğitimleri tekrar yapmıyor ve tabloları bu kayıtlardan oluşturuyor. Bunu Colab oturumu kesilirse kaldığım yerden devam edebilmek için ekledim. Tüm eğitimleri baştan görmek isteyen biri `results/training_log_*_nested.csv` ve `results/training_log_*_final.csv` dosyalarını silerek çalıştırabilir; eğitimler aynı seed'lerle tekrarlanır.
- 03'teki test metriklerini, repository'ye daha önce commit'lediğim `results/test_predictions_locked.csv` dosyasından hesapladım. Notebook yeniden çalıştırıldığında yeni üretilen tahminlerle bu dosya arasındaki fark da yazdırılıyor.

Colab'da (2 çekirdekli CPU) 01 bir dakikadan kısa sürdü. 02'deki Nested CV eğitimleri yaklaşık 2 dakika, 03'teki eğitimler ise yaklaşık 1 dakika sürdü.

## Seed politikası

Yönergeye göre temel seed'i öğrenci numaramın (264312005) son beş hanesine 2026 ekleyerek buldum: 12005 + 2026 = **14031**. Her rastgelelik kaynağına bu değere sabit bir ofset ekleyerek ayrı bir seed verdim (`configs/seeds.json`):

| Kaynak | Seed |
|---|---|
| Development / Test bölünmesi | 14031 |
| Outer StratifiedKFold | 14032 |
| Inner StratifiedKFold | 14033 |
| %15 early-stop alt kümesi | 14034 |
| MLP ağırlık başlangıcı (birincil) | 14035 |
| Seed kararlılığı için ağırlık başlangıcı | 14035, 14135, 14235 |
| Mini-batch sıralaması | 14036 |
| Dropout | 14037 |
| Random Search | 14038 |
| Bootstrap | 14039 |
| Python `random` | 14040 |
| NumPy | 14041 |

Seed kararlılığı deneyinde yalnızca ağırlık-başlangıç seed'ini değiştirdim. PyTorch'ta `torch.use_deterministic_algorithms(True)` kullandım. Aynı donanım ve kütüphane sürümlerinde aynı seed'ler aynı sonucu veriyor; farklı donanımda ise çok küçük sayısal farklar görülebiliyor.

## Sistem ve kütüphane sürümleri

Tüm notebook'ları Google Colab'da çalıştırdım. Her çalıştırmanın ortam bilgisi `results/environment.json` dosyasında kayıtlı.

| | Değer |
|---|---|
| Python | 3.13.18 |
| İşletim sistemi | Linux 6.6.159 (x86_64, glibc 2.39) |
| CPU çekirdeği / RAM | 2 çekirdek / 12,67 GB |
| GPU | Kullanılmadı |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.0 |
| torch | 2.14.1+cpu |

Colab farklı oturumlarda farklı CPU modelleri atadı:

| Notebook | CPU |
|---|---|
| `01_eda.ipynb` | Intel Xeon @ 2.20GHz |
| `02_nested_cv.ipynb` | AMD EPYC 7B12 |
| `03_final_test.ipynb` (nihai seçim, nihai model ve kilitli tahminler) | AMD EPYC 7B12 |
| `03_final_test.ipynb` (test değerlendirmesi) | Intel Xeon @ 2.20GHz |

Kütüphane sürümleri tüm çalıştırmalarda aynı kaldı. Test değerlendirmesinde yeniden üretilen olasılıklar ile kilitli olasılıklar arasındaki en büyük fark 1,2 × 10⁻⁷ oldu ve hiçbir sınıf tahmini değişmedi.

## Deney kaydının zaman sırası

| Commit | İçerik |
|---|---|
| `85830d5`, `ba58251`, `34251a5` | M1–M6, R1–R6, arama uzayı, seçim kuralları ve kat atamaları (Nested CV'den önce) |
| `3a0f5ff`, `b61a08e` | Nested CV sonuçları |
| `09d8715`, `3b6ce62`, `fc1dbe9` | Nihai konfigürasyon, model dosyaları ve etiketsiz `test_predictions_locked.csv` (test metriklerinden önce) |
| `5697d6a`, `d8ad7c2`, `ce3b3ae` | Bağımsız test değerlendirmesi |

Adayları ve seçim kurallarını Nested CV'den önce, test tahminlerini ise test metriklerini hesaplamadan önce ayrı commit'lerle kaydettim. Veri seti kamuya açık olduğu için bu bir kör test garantisi değil, yalnızca deneylerin zaman sırasını gösteren bir kayıt.
