# Chua taşıyıcılı DCSK haberleşmesi

Bu projede bir metin, Chua devresinden üretilen kaotik sinyalle gönderilir. Alıcı önce referans sinyalini, ardından bit 0 için aynı sinyali, bit 1 için işareti çevrilmiş kopyasını alır. DCSK (*Differential Chaos Shift Keying*) bu iki parçanın ilişkisini kullanarak biti çözer.

Deneylerin sorusu şudur: **Chua denklemlerini eğitim kaybına eklemek, alıcının bitleri çözmesini veya temiz taşıyıcıyı kestirmesini iyileştiriyor mu?** Standart yankı durum ağı (ESN) ile fizik bilgili sürümü (PI-ESN) aynı tohumda aynı bitleri ve aynı gürültülü sinyali alır. Aşağıdaki 2. ve 3. bölümdeki 20 tohumlu deneylerde, incelenen dört temel koşulun hiçbirinde PI-ESN için istatistiksel olarak anlamlı bir üstünlük görülmedi.

## İlk çalıştırma

Python 3.11 kullanın. Depo kökünde PowerShell açıp ortamı bir kez kurun.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r kod/requirements.txt
```

CPU üzerinde tekrarlanabilir sonuç için aynı oturumda işlem aygıtını ve iş parçacığı sayısını sabitleyin.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
```

**Örnek deney** 567 karakterlik bir metni +5 dB AWGN kanalından gönderir. Klasik alıcı ve 20 pilot bitle eğitilen iki ağ, aynı gürültülü iletimi çözer.

```powershell
python kod/DCSK/demo_text_pipeline.py --channel awgn --snr 5 --seed 42 --train-bits 20 --n-reservoir 8 --text " Yerleştirme sonuçları açıklanmış. Ege Üniversitesini kazanmışım. Sabah sonucu görünce önce ekrana tekrar baktım, sonra annemi aradım. Babam eve geldiğinde haberi ona kendim vermek istiyorum. İzmir'e gittiğimde kampüsü gezip kütüphaneyi bulacağım. Kayıt tarihlerini ve hazırlamam gereken belgeleri bir kâğıda yazdım. Akşam arkadaşlarımla buluşup bu haberi kutlayacağız. Yarın tren saatlerine bakacağım. İlk gün hangi durakta ineceğimi şimdiden öğrenmek istiyorum. Bir de yanıma sevdiğim iki kitabı alacağım. Bu gece heyecandan kolay kolay uyuyabileceğimi sanmıyorum. "
```

Metin 39 pakette, paketleme dâhil 6.240 bit ve 499.200 sinyal örneği olarak gönderilir. Komut her alıcı için çözülen metni, BER, PER ve MSEₓ değerlerini yazdırır; CPU üzerinde onlarca dakika sürer. BER hatalı bitlerin, PER hatalı paketlerin oranıdır. MSEₓ, temiz taşıyıcının x bileşeni ile alıcının kestirimi arasındaki ortalama karesel hatadır. Üç ölçüde de küçük değer daha iyidir. Klasik korelatör doğrudan bit kararı verdiği için MSEₓ üretmez. Aynı metnin 20 tohumlu koşusunun sonuçları aşağıda 4. bölümdedir.

**Gözlenen çıktı** — tohum 42, CPU.

| Alıcı | Metin eksiksiz çözüldü mü? | BER | PER | Referans bölümünde MSEₓ |
|---|---|---:|---:|---:|
| Klasik korelatör | Evet | 0 | 0 | — |
| ESN | Evet | 0 | 0 | 0,3410 |
| PI-ESN (λ = 0,01) | Evet | 0 | 0 | 0,3446 |

Komutu aynı ortam ve tohumla tekrarlayarak çıktıları karşılaştırabilirsiniz.

Yazılım testlerini çalıştırmak için `python -m pytest -q kod/tests` komutunu kullanın.

## Kayıtlı deney sonuçları

### 1. Chua taşıyıcısı kaotik mi?

Boyutsuz modelde α = 15,6, β<sub>C</sub> = 28, m₀ = −8/7 ve m₁ = −5/7 kullanıldı. Aşağıdaki grafik, klasik dördüncü mertebe Runge–Kutta (RK4) ile 0,01 zaman adımında elde edilen çift sarmalı gösterir.

![Chua yörüngesinin x, y ve z eksenlerinde iki denge noktası çevresinde oluşturduğu çift sarmal](sonuclar/chua_verification_revised/phase_portrait.png)

| Kontrol | Ölçülen sonuç |
|---|---|
| Adım yarılandığında hata ne kadar azalıyor? | Diyot eğiminin sabit olduğu pencerede mertebe 4,00–4,02 (yaklaşık 16 kat azalma). Çift sarmal üzerindeki pencerelerde standart RK4 için ortalama mertebe 2,04 (yaklaşık 4 kat azalma). |
| RK4 ile DOP853 ne kadar süre örtüşüyor? | Örnek yörüngede üç boyutlu durumlar arasındaki uzaklık 10⁻⁶ eşiğini ilk kez 2,22, 0,1 eşiğini ise 15,24 boyutsuz zaman biriminde aştı. |
| Kaosun sayısal göstergesi nedir? | 64 sınırlı başlangıçta en büyük Lyapunov üstelinin ortalaması parçalı analitik referansta **0,4317 ± 0,0006**, RK4’te **0,4351 ± 0,0007**. Belirsizlikler ortalamanın standart hatasıdır. Pozitif üstel yakın yörüngelerin ayrışmasını destekler. |

[Taşıyıcının zaman grafiği](sonuclar/chua_verification_revised/x_time_series.png) · [Yakınsama grafiği](sonuclar/chua_verification_revised/convergence.png) · [RK4–DOP853 karşılaştırması](sonuclar/chua_verification_revised/rk4_dop853.png) · [Sayısal doğrulama özeti](sonuclar/chua_verification_revised/summary.md)

### 2. Seyrek pilot etiketleriyle hangi alıcı daha az bit hatası yapıyor?

Tohumlar **101–120**. Çok yollu kanalda her alıcı aynı 150 bitlik pilotu aldı. Eğitim için pilotun kullanılabilir ilk 590 veya 59 anında temiz Chua durumu verildi. Bunlar kullanılabilir 5.900 anın %10’u ve %1’idir. Alıcı ayarları ayrı doğrulama bitleriyle seçildi. SNR, örnek başına sinyal-gürültü oranıdır.

Tablodaki hata sayıları her alıcı ve koşul için **120.000 test biti** üzerindendir: 20 tohumun her birinde 6 yörünge, her yörüngede 1.000 bit. Son sütun, ESN ile PI-ESN’nin 20 eşleştirilmiş tohumdaki BER farkı için Benjamini–Hochberg düzeltmeli Wilcoxon p değeridir.

| SNR | Temiz etiket | Klasik | Wiener | ESN | PI-ESN | Düzeltilmiş p |
|---|---:|---:|---:|---:|---:|---:|
| −5 dB | 590 | 9.084 | 5.353 | 7.360 | 7.257 | 0,879 |
| −5 dB | 59 | 9.084 | 5.990 | 7.876 | 7.479 | 0,879 |
| −2 dB | 590 | 1.711 | 1.240 | 2.537 | 2.396 | 0,263 |
| −2 dB | 59 | 1.711 | 1.826 | 2.961 | 3.010 | 0,106 |

−5 dB ve 59 etikette PI-ESN toplamda 397 daha az hata yaptı. Aynı koşulda 20 tohumun 10’unda daha iyi, birinde eşit, dokuzunda daha kötü sonuç verdi. Dört karşılaştırmanın tamamında düzeltilmiş p değeri 0,05’in üzerinde kaldı. [Alıcı başına sonuçlar](sonuclar/ip2_seyrek_etiket/ozet.csv) · [Eşleştirilmiş test sonuçları](sonuclar/ip2_seyrek_etiket/karar.csv)

### 3. Ayarlar taşıyıcı kestirimi için seçilince ne oluyor?

Tohumlar **201–220**. Bu kez her modelin ayarları, ayrı bir doğrulama yörüngesinde en düşük MSEₓ’i verecek şekilde seçildi. Seçimde, pilot etiketlerine ek olarak 39.900 temiz x değeri kullanıldı. Seçilen modeller tohum başına altı yeni yörüngede değerlendirildi. Tabloda test MSEₓ ortalamaları ve dört birincil karşılaştırmanın Holm düzeltmeli p değerleri verilmiştir.

| SNR | Temiz etiket | ESN MSEₓ | PI-ESN MSEₓ | PI-ESN’nin daha iyi olduğu tohum | Düzeltilmiş p |
|---|---:|---:|---:|---:|---:|
| −5 dB | 590 | 1,31255 | 1,31336 | 6/20 | 1,000 |
| −5 dB | 59 | 1,36934 | 1,37458 | 4/20 | 1,000 |
| −2 dB | 590 | 0,97514 | 0,97432 | 8/20 | 1,000 |
| −2 dB | 59 | 1,03834 | 1,03873 | 5/20 | 1,000 |

PI-ESN’nin ortalama hatası yalnızca −2 dB ve 590 etikette daha düşüktü. O koşulda da eşleştirilmiş farkın %95 güven aralığı sıfırı içeriyordu. [Güven aralıkları ve kararlar](sonuclar/ip2_tasiyici_mse_x/birincil_karar.csv) · [Tohum bazında sonuçlar](sonuclar/ip2_tasiyici_mse_x/tohum_sonuclari.csv)

### 4. Uzun bir metin hangi gürültü düzeyine kadar eksiksiz çözülüyor?

Tohumlar **301–320**. İlk çalıştırmadaki 567 karakterlik metin 39 pakette, paketleme dâhil 6.240 bit olarak AWGN kanalından gönderildi. Her tohumda klasik alıcı, ESN ve dört farklı fizik ağırlığıyla PI-ESN aynı gürültülü sinyali çözdü. Ağlar 20 pilot bit ve 8 birimlik rezervuar kullandı. SNR, örnek başına sinyal-gürültü oranıdır.

Tablodaki hata sayıları her alıcı ve SNR için **124.800 bit** üzerindendir: 20 tohumun her birinde 6.240 bit. Son üç sütun, metnin tamamını hatasız çözen tohum sayısıdır. PI-ESN sütunları λ = 10⁻⁵ ağırlığı içindir.

| SNR | Klasik hata | ESN hata | PI-ESN hata | Klasik tam metin | ESN tam metin | PI-ESN tam metin |
|---|---:|---:|---:|---:|---:|---:|
| −14 dB | 50.502 | 48.151 | 48.150 | 0/20 | 0/20 | 0/20 |
| −11 dB | 39.936 | 34.796 | 34.791 | 0/20 | 0/20 | 0/20 |
| −8 dB | 23.496 | 16.910 | 16.915 | 0/20 | 0/20 | 0/20 |
| −5 dB | 6.688 | 3.517 | 3.519 | 0/20 | 0/20 | 0/20 |
| −2 dB | 289 | 121 | 121 | 0/20 | 0/20 | 0/20 |
| 0 dB | 4 | 1 | 1 | 16/20 | 19/20 | 19/20 |
| +2 dB | 0 | 0 | 0 | 20/20 | 20/20 | 20/20 |
| +5 dB | 0 | 0 | 0 | 20/20 | 20/20 | 20/20 |
| +8 dB | 0 | 0 | 0 | 20/20 | 20/20 | 20/20 |

+2 dB ve üzerinde üç alıcı da metni 20 tohumun tamamında eksiksiz çözdü. −2 dB ve altında altı alıcının hiçbiri metni eksiksiz çözemedi. λ = 10⁻⁵ ağırlıklı PI-ESN’nin hata sayıları ESN’ninkilerle hemen hemen aynıdır. Aynı klasörde, mesaj sırasında gürültü gücünün değiştiği iki senaryonun sonuçları da bulunur.

![Sabit SNR taramasında altı alıcının BER, PER ve MSEₓ eğrileri](sonuclar/ip2_uzun_metin/sabit_snr_taramasi.png)

[Alıcı başına sonuçlar](sonuclar/ip2_uzun_metin/ozet.csv) · [Tohum bazında sonuçlar ve çözülen metinler](sonuclar/ip2_uzun_metin/tohum_sonuclari.csv) · [Değişken gürültü özeti](sonuclar/ip2_uzun_metin/profil_ozeti.csv)

## Deneyleri yeniden çalıştırma

- **Chua doğrulaması.** Depo kökünde `python kod/chua_verification.py --outdir sonuclar/yeni_chua_dogrulama` komutu tabloları ve grafikleri üretir. `--quick` seçeneği küçük örneklemle kurulumu sınar. Kayıtlı sonuçlardaki `paired_rk4_dop853_*` dosyaları ve `summary.md` içindeki eşleştirilmiş RK4–DOP853 bölümü, betiğin depoda henüz yer almayan daha yeni bir sürümüyle üretildi; bu komut onları üretmez.
- **Seyrek etiket BER deneyi.** GPU etkin Colab oturumunda [İP2 notebook’unun](experiments/IP2_DCSK_Demo_Optuna.ipynb) 1 ve 2 numaralı kod hücrelerini çalıştırın. [Seyrek etiket betiğini](experiments/IP2_seyrek_etiket_hucre.py) Colab dosyalar panelinden `/content/` altına yükleyin. Aynı notebook’ta yeni bir hücrede `%run -i /content/IP2_seyrek_etiket_hucre.py` çalıştırın. Böylece betik, ilk iki hücrede açılan kaynak sürümünü ve çıktı ayarlarını kullanır.
- **Taşıyıcı MSEₓ deneyi.** Depo kökünde `python experiments/IP2_tasiyici_mse_x.py --output sonuclar/yeni_tasiyici_kosusu` komutunu çalıştırın. Betik deneyde kullanılan kaynak sürümünü içerir. Kısa yazılım denetimi için `--smoke` ekleyin. GPU kullanmak için CUDA destekli PyTorch’un GPU’yu görebildiği bir oturum açın.
- **Uzun metin deneyi.** Koşunun metni, tohumları, SNR düzeyleri ve eğitim ayarları [ayarlar.json](sonuclar/ip2_uzun_metin/ayarlar.json) dosyasındadır. Bu koşuyu üreten Colab defteri depoda yer almıyor.

## Dosya rehberi

`kod/` simülasyon ve analiz kodunu, `experiments/` iki İP2 deneyini çalıştıran dosyaları, `sonuclar/` ise kaydedilmiş ölçümleri içerir. Aşağıdaki başlıkları açarak her dosyaya ve açıklamasına ulaşabilirsiniz.

<details>
<summary>Simülasyon kodu, deney betikleri ve testler</summary>

| Dosya | Ne işe yarar? |
|---|---|
| [chua.py](kod/chua.py) | Boyutsuz Chua denklemlerini tanımlar ve RK4 ile taşıyıcı yörüngesini üretir. |
| [chua_verification.py](kod/chua_verification.py) | Adım yarılama, DOP853 karşılaştırması ve Lyapunov deneylerini yürütür. Tabloları ve grafikleri kaydeder. |
| [characterize_chua.py](kod/characterize_chua.py) | Denge noktalarını, Lyapunov spektrumunu ve parametre değiştikçe oluşan çatallanmaları inceler. |
| [run_experiment.py](kod/run_experiment.py) | Kanal, SNR, pilot uzunluğu ve alıcı seçeneklerini tarayıp her tekrarın ölçümlerini kaydeder. |
| [analysis.py](kod/analysis.py) | Deney çıktılarından BER eğrileri ve alıcı karşılaştırmaları üretir. |
| [seeding.py](kod/seeding.py) | Tek ana tohumdan bit, kanal, gürültü ve eğitim için rastgele sayı akışları türetir. |
| [provenance.py](kod/provenance.py) | Çıktının hangi kod sürümü, tohum ve ayarlarla üretildiğini kaydeder. |
| [requirements.txt](kod/requirements.txt) | Python bağımlılıklarını ve sürüm gereksinimlerini listeler. |
| [__init__.py](kod/DCSK/__init__.py) | DCSK klasörünü Python paketi olarak tanımlar. |
| [textbits.py](kod/DCSK/textbits.py) | Metni UTF-8 baytlarına çevirir, CRC-8 ile paketler ve alınan paketlerden metni geri oluşturur. |
| [dcsk.py](kod/DCSK/dcsk.py) | Bitleri Chua taşıyıcısıyla modüle eder, klasik korelasyon kararını ve bit hata oranını hesaplar. |
| [channel.py](kod/DCSK/channel.py) | Toplamsal beyaz Gauss gürültüsü (AWGN) veya çok yollu kanal uygular. |
| [receivers.py](kod/DCSK/receivers.py) | Alıcılara ortak `receiver(rx)` arayüzünü sağlar. Girdi gürültülü dalga biçimi, çıktı kestirilen bitlerdir. |
| [esn.py](kod/DCSK/esn.py) | ESN rezervuarını ve çıkış katmanını tanımlar. PI-ESN eğitiminde kayba Chua dinamiği terimini ekler. |
| [ekf.py](kod/DCSK/ekf.py) | Chua modelini kullanan genişletilmiş Kalman filtresiyle durum kestirir. |
| [linear_receivers.py](kod/DCSK/linear_receivers.py) | Hareketli ortalama ve Wiener filtresiyle karşılaştırma alıcıları sağlar. |
| [pipeline.py](kod/DCSK/pipeline.py) | Verici, pilotla alıcı eğitimi, kestirim ve metin çözmeyi bir araya getirir. |
| [demo_text_pipeline.py](kod/DCSK/demo_text_pipeline.py) | Komut satırından verilen metni gönderir, her alıcının çözdüğü metni ve hata ölçülerini yazdırır. |
| [linkbudget.py](kod/DCSK/linkbudget.py) | Örnek başına SNR ile bit enerjisi/gürültü yoğunluğu oranı arasında dönüşüm yapar ve AWGN için analitik BER hesaplar. |
| [validate_chain_classical.py](kod/DCSK/validate_chain_classical.py) | Klasik alıcının benzetim sonucunu analitik AWGN eğrisiyle karşılaştırır. |
| [IP2_DCSK_Demo_Optuna.ipynb](experiments/IP2_DCSK_Demo_Optuna.ipynb) | Colab ortamını hazırlar, deneydeki kaynak sürümünü açar ve Optuna ile demo ayarlarını tarar. |
| [IP2_seyrek_etiket_hucre.py](experiments/IP2_seyrek_etiket_hucre.py) | Temiz pilot etiketlerini seyrelterek bit kestirimini ölçer (tohumlar 101–120). |
| [IP2_tasiyici_mse_x.py](experiments/IP2_tasiyici_mse_x.py) | Aday alıcıları temiz doğrulama taşıyıcısındaki MSE ile seçer ve yeni yörüngelerde sınar (tohumlar 201–220). |
| [test_demo_pipeline.py](kod/tests/test_demo_pipeline.py) | Demonun iki öğrenen alıcıya verdiği eğitim ve kanal ayarlarını sınar. |
| [test_seeding.py](kod/tests/test_seeding.py) | Tohum akışlarını, ortak bitleri, pilotu ve gürültüyü sınar. |
| [test_link_accounting.py](kod/tests/test_link_accounting.py) | BER paydasının gönderilen bitlerin tamamını kapsadığını denetler. |
| [test_linkbudget.py](kod/tests/test_linkbudget.py) | SNR dönüşümlerini ve analitik BER hesaplarını sınar. |
| [test_textbits.py](kod/tests/test_textbits.py) | Metin, paket, CRC-8 ve bit dizisi dönüşümlerini sınar. |
| [pytest.ini](pytest.ini) | Test dizinini ve Python modül arama yolunu ayarlar. |
| [.gitattributes](.gitattributes) · [.gitignore](.gitignore) | İlki dosya baytlarının Git tarafından dönüştürülmesini, ikincisi sanal ortam ve önbelleklerin depoya alınmasını önler. |

</details>

<details>
<summary>Çıktı dosyaları ve grafikler</summary>

| Dosya | Ne işe yarar? |
|---|---|
| [summary.md](sonuclar/chua_verification_revised/summary.md) · [checks.csv](sonuclar/chua_verification_revised/checks.csv) | Chua doğrulamasının açıklamalı özeti ve her sayısal kontrolün ölçümü, eşiği ve sonucu. |
| [phase_portrait.png](sonuclar/chua_verification_revised/phase_portrait.png) · [phase_portrait.pdf](sonuclar/chua_verification_revised/phase_portrait.pdf) | Aynı çift sarmalın üç boyutlu faz portresi. |
| [x_time_series.png](sonuclar/chua_verification_revised/x_time_series.png) · [x_time_series.pdf](sonuclar/chua_verification_revised/x_time_series.pdf) | Taşıyıcı olarak kullanılan x bileşeninin zamana göre değişimi. |
| [convergence.csv](sonuclar/chua_verification_revised/convergence.csv) · [convergence.png](sonuclar/chua_verification_revised/convergence.png) · [convergence.pdf](sonuclar/chua_verification_revised/convergence.pdf) | Her adım boyunda ölçülen hata ve gözlenen yakınsama mertebesi. |
| [rk4_dop853.csv](sonuclar/chua_verification_revised/rk4_dop853.csv) · [rk4_dop853_summary.csv](sonuclar/chua_verification_revised/rk4_dop853_summary.csv) · [rk4_dop853.png](sonuclar/chua_verification_revised/rk4_dop853.png) · [rk4_dop853.pdf](sonuclar/chua_verification_revised/rk4_dop853.pdf) | Tek başlangıç için çözücüler arası uzaklık, seçili zamanların özeti ve karşılaştırma grafiği. |
| [solver_ensemble.csv](sonuclar/chua_verification_revised/solver_ensemble.csv) · [solver_ensemble_curves.csv](sonuclar/chua_verification_revised/solver_ensemble_curves.csv) · [solver_ensemble.png](sonuclar/chua_verification_revised/solver_ensemble.png) · [solver_ensemble.pdf](sonuclar/chua_verification_revised/solver_ensemble.pdf) | Birden çok başlangıçta her çözücünün referansa göre hata istatistikleri ve hatanın zaman içindeki seyri. |
| [paired_rk4_dop853_summary.csv](sonuclar/chua_verification_revised/paired_rk4_dop853_summary.csv) · [paired_rk4_dop853_first_passage.csv](sonuclar/chua_verification_revised/paired_rk4_dop853_first_passage.csv) · [paired_rk4_dop853_curves.csv](sonuclar/chua_verification_revised/paired_rk4_dop853_curves.csv) | Aynı 200 başlangıçta RK4 ile DOP853 arasındaki uzaklığın 10⁻⁶, 10⁻³ ve 0,1 eşiklerini ilk aşma zamanları: özet, başlangıç bazında değerler ve medyan uzaklık eğrisi. |
| [lyapunov_table.csv](sonuclar/chua_verification_revised/lyapunov_table.csv) · [lyapunov_pooled.csv](sonuclar/chua_verification_revised/lyapunov_pooled.csv) · [lyapunov_robustness.csv](sonuclar/chua_verification_revised/lyapunov_robustness.csv) | Sırasıyla başlangıç bazında üsler, başlangıçlar üzerinden ortalamalar ve hesap yönteminin ayarlarına duyarlılık. |
| [lyapunov_convergence.png](sonuclar/chua_verification_revised/lyapunov_convergence.png) · [lyapunov_convergence.pdf](sonuclar/chua_verification_revised/lyapunov_convergence.pdf) · [lyapunov_dt.png](sonuclar/chua_verification_revised/lyapunov_dt.png) · [lyapunov_dt.pdf](sonuclar/chua_verification_revised/lyapunov_dt.pdf) | Lyapunov tahmininin ölçüm süresiyle yakınsaması ve integrasyon adımına duyarlılığı. |
| [invariant_statistics.csv](sonuclar/chua_verification_revised/invariant_statistics.csv) · [invariant_statistics.png](sonuclar/chua_verification_revised/invariant_statistics.png) · [invariant_statistics.pdf](sonuclar/chua_verification_revised/invariant_statistics.pdf) | Çözücülerin uzun dönem taşıyıcı istatistiklerini karşılaştırır. |
| [chua_verification.manifest.json](sonuclar/chua_verification_revised/chua_verification.manifest.json) · [chua_verification.log](sonuclar/chua_verification_revised/chua_verification.log) | Doğrulama koşusunun yapılandırması ve çalışma günlüğü. |
| [ayarlar.json](sonuclar/ip2_seyrek_etiket/ayarlar.json) · [kurallar.txt](sonuclar/ip2_seyrek_etiket/kurallar.txt) | Seyrek etiket deneyinin tohumları, ayarları ve önceden belirlenmiş karar kuralları. |
| [butun_ayarlar.csv](sonuclar/ip2_seyrek_etiket/butun_ayarlar.csv) · [secilen_ayarlar.csv](sonuclar/ip2_seyrek_etiket/secilen_ayarlar.csv) | Tüm adayların ölçümleri ve her tohumda doğrulama bitleriyle seçilen ayarlar. |
| [ozet.csv](sonuclar/ip2_seyrek_etiket/ozet.csv) · [karar.csv](sonuclar/ip2_seyrek_etiket/karar.csv) · [karsilastirmalar.csv](sonuclar/ip2_seyrek_etiket/karsilastirmalar.csv) | Alıcı başına toplam hatalar, dört birincil BER kararı ve diğer eşleştirilmiş karşılaştırmalar. |
| [duyarlilik.csv](sonuclar/ip2_seyrek_etiket/duyarlilik.csv) · [en_iyi_sabit_ayar.csv](sonuclar/ip2_seyrek_etiket/en_iyi_sabit_ayar.csv) | Sonucun ayarlara duyarlılığı ve test BER’ine göre geriye dönük seçilen sabit ayarlar. |
| [ayarlar.json](sonuclar/ip2_tasiyici_mse_x/ayarlar.json) · [protokol.txt](sonuclar/ip2_tasiyici_mse_x/protokol.txt) | Taşıyıcı kestirimi deneyinin ortamı, tohumları, doğrulama etiket bütçesi ve seçim kuralları. |
| [dogrulama_adaylari.csv](sonuclar/ip2_tasiyici_mse_x/dogrulama_adaylari.csv) · [test_yorungeleri.csv](sonuclar/ip2_tasiyici_mse_x/test_yorungeleri.csv) | Her adayın doğrulama ölçümleri ve seçilen alıcıların yörünge bazında test sonuçları. |
| [tohum_sonuclari.csv](sonuclar/ip2_tasiyici_mse_x/tohum_sonuclari.csv) · [ozet.csv](sonuclar/ip2_tasiyici_mse_x/ozet.csv) | Altı test yörüngesinin tohum içindeki sonuçları ve alıcı başına genel ortalamalar. |
| [eslesmis_mse_x.csv](sonuclar/ip2_tasiyici_mse_x/eslesmis_mse_x.csv) · [birincil_karar.csv](sonuclar/ip2_tasiyici_mse_x/birincil_karar.csv) | Tohum içinde eşleştirilmiş taşıyıcı hataları ve dört birincil karşılaştırmanın güven aralıkları ile p değerleri. |
| [secim_olcutu_etkisi.csv](sonuclar/ip2_tasiyici_mse_x/secim_olcutu_etkisi.csv) · [ayar_duyarliligi.csv](sonuclar/ip2_tasiyici_mse_x/ayar_duyarliligi.csv) | Ayar seçimini BER’den MSE’ye geçirmenin etkisi ve adayların hangi sıklıkta seçildiği. |
| [ayarlar.json](sonuclar/ip2_uzun_metin/ayarlar.json) | Uzun metin deneyinin metni, tohumları, SNR düzeyleri ve eğitim ayarları. |
| [tohum_sonuclari.csv](sonuclar/ip2_uzun_metin/tohum_sonuclari.csv) · [ozet.csv](sonuclar/ip2_uzun_metin/ozet.csv) · [eslesmis_farklar.csv](sonuclar/ip2_uzun_metin/eslesmis_farklar.csv) | Sabit SNR taramasında tohum bazında sonuçlar ve çözülen metinler, alıcı başına toplamlar ve PI-ESN ile ESN arasındaki eşleştirilmiş farklar. |
| [sabit_snr_taramasi.png](sonuclar/ip2_uzun_metin/sabit_snr_taramasi.png) | Sabit SNR taramasında altı alıcının BER, PER ve MSEₓ eğrileri. |
| [gurultu_plani.csv](sonuclar/ip2_uzun_metin/gurultu_plani.csv) · [ornek_snr_plani.png](sonuclar/ip2_uzun_metin/ornek_snr_plani.png) | Gürültü gücünün mesaj içinde değiştiği iki senaryoda her paketin hedef SNR’si ve gürültü gücü; tohum 301 için grafiği. |
| [profil_tohum_sonuclari.csv](sonuclar/ip2_uzun_metin/profil_tohum_sonuclari.csv) · [profil_paketleri.csv](sonuclar/ip2_uzun_metin/profil_paketleri.csv) · [profil_ozeti.csv](sonuclar/ip2_uzun_metin/profil_ozeti.csv) | Değişken gürültü ve eşit enerjili sabit kontrol için tohum, paket ve alıcı bazında sonuçlar. |
| [profil_eslesmis_farklar.csv](sonuclar/ip2_uzun_metin/profil_eslesmis_farklar.csv) · [profil_fizik_agirligi_farklari.csv](sonuclar/ip2_uzun_metin/profil_fizik_agirligi_farklari.csv) | Değişken gürültü ile sabit kontrol arasındaki ve PI-ESN ile ESN arasındaki eşleştirilmiş farklar. |
| [paket_snr_seviyeleri.csv](sonuclar/ip2_uzun_metin/paket_snr_seviyeleri.csv) · [dususten_sonraki_paketler.csv](sonuclar/ip2_uzun_metin/dususten_sonraki_paketler.csv) | Paketlerin SNR düzeyine göre ve her SNR düşüşünden sonraki ilk üç paket için hata oranları. |

</details>
