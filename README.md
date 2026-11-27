# Chua taşıyıcılı DCSK alıcı deneyleri

Klasik DCSK korelatörü, ESN ve fizik bilgili ESN aynı iletimde aynı gürültülü sinyali alır. Alıcılar `receiver(rx)` çağrısıyla kestirilen bitleri döndürür. Demo taşıyıcıyı, pilotu ve kanal gürültüsünü ana tohumdan üretir.

## Kurulum ve ilk deney

Python 3.11 ile depo kökünde, PowerShell üzerinden kurulumu yapın.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r kod/requirements.txt
```

CPU üzerinde tekrarlanabilir örnek için aynı oturumda işlemci ayarlarını sabitleyin.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
```

Örnek deney tek komutla çalışır.

```powershell
python kod/DCSK/demo_text_pipeline.py --channel awgn --snr 5 --seed 42 --train-bits 20 --n-reservoir 8 --text ab
```

Bu örnekte üç alıcı da `ab` metnini çözer. Aynı ortamda komutu iki kez çalıştırarak çıktıları karşılaştırabilirsiniz. Tohum akışları, alıcıların eğitim ayarları, bit ve paket işlemleri için testleri aşağıdaki komut çalıştırır.

```powershell
python -m pytest -q kod/tests
```

Chua denklemleri [chua.py](kod/chua.py), modülasyon [dcsk.py](kod/DCSK/dcsk.py), kanal [channel.py](kod/DCSK/channel.py) ve ortak alıcı arayüzü [receivers.py](kod/DCSK/receivers.py) içindedir. Deney ızgarasının giriş noktası [run_experiment.py](kod/run_experiment.py) dosyasıdır.

## İP2 deney kayıtları

Her iki deney 150 bitlik pilot, çok yollu kanal ve örnek başına −5 ve −2 dB SNR kullanır. Her tohumun testinde her biri 1.000 bitlik altı yörünge vardır. Karşılaştırmalar tohum içinde eşleştirilmiştir.

| Deney | Birincil sonuç | Tohum bazında kayıtlar | Kullanılan ayarlar |
|---|---|---|---|
| Seyrek etiketle bit kestirimi, tohumlar 101–120 | [BER karşılaştırması](sonuclar/ip2_seyrek_etiket/karar.csv) | [Doğrulamada seçilen alıcılar ve test hataları](sonuclar/ip2_seyrek_etiket/secilen_ayarlar.csv) | [Ayarlar](sonuclar/ip2_seyrek_etiket/ayarlar.json) |
| Temiz taşıyıcı kestirimi, tohumlar 201–220 | [Taşıyıcı MSE karşılaştırması](sonuclar/ip2_tasiyici_mse_x/birincil_karar.csv) | [Alıcı ve seçim kuralı bazında sonuçlar](sonuclar/ip2_tasiyici_mse_x/tohum_sonuclari.csv) | [Ayarlar](sonuclar/ip2_tasiyici_mse_x/ayarlar.json) |

**Seyrek etiket deneyini Colab'da çalıştırma.** GPU çalışma zamanında [İP2 notebook'unun](experiments/IP2_DCSK_Demo_Optuna.ipynb) 1 ve 2 numaralı kod hücrelerini çalıştırın. Bunlar ortamı hazırlar ve arşivlenmiş kaynak sürümünü açar. [Seyrek etiket betiğini](experiments/IP2_seyrek_etiket_hucre.py) Colab'ın dosyalar panelinden `/content/` altına yükleyin. Ardından aynı notebook'ta yeni bir hücre çalıştırın. `-i` seçeneği önceki hücrelerde tanımlanan kaynak sürümü ve çıktı ayarlarını kullanır.

```python
%run -i /content/IP2_seyrek_etiket_hucre.py
```

**Taşıyıcı kestirimi deneyini çalıştırma.** [Taşıyıcı kestirim betiği](experiments/IP2_tasiyici_mse_x.py) deneyde kullanılan kaynak sürümünü içerir. GPU kullanacaksanız CUDA destekli PyTorch ile GPU'nun görünür olduğu bir oturum açın. Aşağıdaki komut 20 tohumlu tam deneyi yeni bir çıktı klasörüne yazar. Küçük bir çalıştırma denetimi için komuta `--smoke` ekleyebilirsiniz.

```powershell
python experiments/IP2_tasiyici_mse_x.py --output sonuclar/yeni_tasiyici_kosusu
```
