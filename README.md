# PyTorch MNIST Digit Classifier

MNIST el yazısı rakam veri setindeki `0-9` sınıflarını tanımak için PyTorch ile
geliştirilmiş, tam bağlantılı küçük bir sinir ağı projesidir. Repo; eğitim ve
değerlendirme kodunu, veri indirme aracını, smoke testlerini ve önceden eğitilmiş
checkpoint'i birlikte içerir.

Bu proje bir CNN kullanmaz. `28 × 28` piksellik görüntü düzleştirilir ve iki gizli
katmanlı bir MLP'ye verilir. Amaç, temel PyTorch eğitim döngüsünü, model kaydetme
ve yüklemeyi, test değerlendirmesini ve tek görselle çıkarımı anlaşılır biçimde
göstermektir.

## Sonuç

Repo içindeki `models/mnist_model.pth` checkpoint'i standart 10.000 görüntülük
MNIST test ayrımında yeniden doğrulanmıştır:

| Metrik | Sonuç |
| --- | ---: |
| Test doğruluğu | **%97,79** |
| Doğru tahmin | **9.779 / 10.000** |
| Model parametresi | **109.386** |
| Checkpoint boyutu | Yaklaşık **430 KiB** |

Checkpoint'in SHA-256 değeri:

```text
25C125A97E981602F5B274901EC7CED499C8B1518B8F044E19E2C4E192D088BC
```

## Hızlı başlangıç: kendi görselini sınıflandır

Önceden eğitilmiş model repoya dahildir. Kendi JPG veya PNG görselinizi
sınıflandırmak için MNIST veri setini indirmeniz gerekmez.

```bash
git clone https://github.com/Ramazan-yildirim/pytorch-mnist-digit-classifier.git
cd pytorch-mnist-digit-classifier
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

MNIST biçimine benzer, siyah arka plan üzerinde açık renkli bir rakam için:

```bash
python predict.py image path/to/digit.png
```

Görsel siyah rakam ve beyaz arka plana sahipse renkleri ters çevirmek için:

```bash
python predict.py image path/to/digit.png --invert
```

Örnek çıktı biçimi:

```text
Predicted digit: 7
Confidence: 99.12%
Top 3 predictions:
  1. 7: 99.12%
  2. 1: 0.54%
  3. 9: 0.21%
```

Girdi görseli gri tona ve `28 × 28` boyutuna dönüştürülür. Model MNIST benzeri,
ortalanmış tek rakamlarda daha iyi çalışır.

## Proje yapısı

```text
pytorch-mnist-digit-classifier/
├── models/
│   └── mnist_model.pth          # Önceden eğitilmiş state-dict
├── scripts/
│   └── prepare_data.py          # MNIST train/test verisini indirir
├── tests/
│   └── test_smoke.py            # Mimari ve checkpoint testleri
├── dataset.py                   # Ortak MNIST veri yükleme yardımcısı
├── model.py                     # MLP mimarisi
├── train.py                     # Eğitim ve final test değerlendirmesi
├── predict.py                   # Test raporu ve tek görsel tahmini
├── requirements.txt             # Standart bağımlılıklar
└── requirements-cu130.txt       # CUDA 13.0 PyTorch wheel seçeneği
```

`data/`, `.venv/` ve üretilen `reports/` klasörü Git'e eklenmez. Böylece repo
yalnızca kaynak kodu, belgeleri ve küçük eğitilmiş checkpoint'i saklar.

## Model mimarisi

```text
Input: 1 × 28 × 28
  └─ Flatten                         → 784
     └─ Linear(784 → 128) + ReLU
        └─ Linear(128 → 64) + ReLU
           └─ Linear(64 → 10)        → class logits
```

Modelde convolution, dropout veya batch normalization yoktur. Tüm
`109.386` parametre eğitilebilirdir. Checkpoint yalnızca `state_dict` içerir ve
yüklenirken `weights_only=True` kullanılır.

## Bağımlılık kurulumu

Standart kurulum:

```bash
pip install -r requirements.txt
```

Temel sürümler:

```text
torch==2.13.0
torchvision==0.28.0
matplotlib==3.11.1
scikit-learn==1.9.0
Pillow==12.3.0
```

CUDA 13.0 için hazırlanmış PyTorch wheel kaynağını kullanmak isterseniz:

```bash
pip install -r requirements-cu130.txt
```

Başka bir CUDA sürümü, ROCm veya platforma özgü kurulum için
[resmî PyTorch kurulum seçicisini](https://pytorch.org/get-started/locally/)
kullanın. Kurulumu kontrol etmek için:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Proje Python 3.12, PyTorch 2.13 ve CUDA 13.0 ortamında test edilmiştir. Eğitim ve
tahmin kodu CUDA varsa GPU'yu, aksi halde CPU'yu otomatik seçer.

## MNIST verisini hazırlama

MNIST, `0-9` rakamlarından oluşan 60.000 eğitim ve 10.000 test görüntüsü içerir.
Her görüntü gri tonlu ve `28 × 28` pikseldir.

Veriyi indirmek için:

```bash
python scripts/prepare_data.py
```

Betik `torchvision.datasets.MNIST` kullanarak iki ayrımı `data/` altına indirir.
İndirme bir kez tamamlandıktan sonra eğitim ve değerlendirme çevrimdışı
çalışabilir.

Kaynaklar:

- [MNIST resmî veri seti sayfası](https://yann.lecun.org/exdb/mnist/)
- [Torchvision MNIST dokümantasyonu](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

MNIST görüntüleri bu repoda yeniden yayımlanmaz; kullanım koşulları veri
kaynağından ayrıca değerlendirilmelidir.

## Checkpoint'i test kümesinde değerlendirme

Önce MNIST verisini hazırlayın, ardından:

```bash
python predict.py evaluate
```

Komut test doğruluğunu konsola yazdırır ve aşağıdaki dosyaları oluşturur:

```text
reports/confusion_matrix.png
reports/misclassified_examples.png
```

Grafikler ekranda pencere açmadan dosyaya yazılır; bu nedenle komut terminal,
uzak sunucu ve CI ortamlarında da kullanılabilir. Çıktı klasörü değiştirilebilir:

```bash
python predict.py evaluate --output-dir my-reports
```

## Modeli yeniden eğitme

Veri hazırlanmışsa varsayılan 10 epoch eğitimi başlatın:

```bash
python train.py
```

Veri henüz yoksa eğitim komutu indirmeyi de yapabilir:

```bash
python train.py --download
```

Varsayılan hiperparametreler:

| Parametre | Değer |
| --- | ---: |
| Epoch | 10 |
| Batch size | 64 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Kayıp | Cross-entropy |
| Seed | 42 |

Komut satırından değiştirilebilir:

```bash
python train.py --epochs 5 --batch-size 128 --learning-rate 0.0005
```

Eğitim her epoch için eğitim kaybı ve doğruluğunu gösterir. Test kümesi eğitim
boyunca model seçmek için kullanılmaz; yalnızca eğitim tamamlandığında bir kez
değerlendirilir. Son model `models/mnist_model.pth` üzerine kaydedilir.

## Testler

Modelin çıktı şeklini, parametre sayısını ve repodaki checkpoint'in mimariye
uyumunu doğrulamak için:

```bash
python -m unittest discover -s tests -v
```

Bu testler MNIST verisini indirmeden çalışır.

## Sınırlamalar

- MLP görüntünün uzamsal yapısını özel olarak kullanmaz; bir CNN daha güçlü bir
  mimari olabilir.
- Checkpoint'in özgün eğitim koşusunda seed sabit değildi; güncel kod yeni
  eğitimler için `42` kullanır fakat donanımlar arasında küçük farklar oluşabilir.
- Haricî görsel dönüşümü yalnızca gri ton, yeniden boyutlandırma ve isteğe bağlı
  renk ters çevirmesi yapar; otomatik kırpma veya merkezleme yoktur.
- Model yalnızca tek bir rakam bekler ve görüntü rakam içermese bile `0-9`
  sınıflarından birini üretir.
- Model gerçek dünya veya güvenlik açısından kritik kararlar için tasarlanmamıştır.

## Lisans

Bu repoda henüz açık kaynak lisansı bulunmamaktadır. Bir lisans eklenene kadar
kaynak kodun yeniden kullanım, değiştirme ve dağıtım hakları otomatik olarak
verilmiş sayılmaz. MNIST veri setinin kullanım koşulları kod lisansından ayrıca
değerlendirilmelidir.
