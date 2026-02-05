# Çiçek Sınıflandırma Projesi (ViT-B/16)

102 sınıflı çiçek sınıflandırma projesi. Vision Transformer **ViT‑B/16** modeli kullanılarak transfer learning ile eğitilmiştir. FastAPI backend ve React frontend ile modern bir web arayüzü sunar.

## Özellikler

- **Model**: ViT‑B/16 (ImageNet pretrained, `torchvision.models.vit_b_16`)
- **Sınıf Sayısı**: 102 çiçek türü
- **Transfer Learning**: Kademeli fine‑tuning (classifier → son bloklar → tüm model)
- **Anti-Overfitting**: MixUp augmentation, label smoothing, early stopping
- **Learning Rate Scheduler**: CosineAnnealingLR (azalan öğrenme oranı)
- **TTA**: Test Time Augmentation ile daha kararlı tahmin (isteğe bağlı)
- **Web Arayüzü**: FastAPI backend + React frontend
- **AI Bakım Önerileri**: Gemini API ile otomatik çiçek bakım önerileri

## Kurulum

### 1. Repository'yi klonlayın

```bash
git clone https://github.com/KULLANICI_ADIN/flower-classification.git
cd flower-classification
```

### 2. Python Bağımlılıklarını Yükleyin

```bash
pip install -r requirements.txt
```

### 3. Veri Setini Hazırlayın

Oxford 102 Flowers veri setini indirip şu yapıya yerleştirin:

```text
data/
├── imagelabels.mat
├── setid.mat
└── sorted/
    ├── train/
    │   └── image_*.jpg
    ├── valid/
    │   └── image_*.jpg
    └── test/
        └── image_*.jpg
```

**Not:** Veri seti GitHub'a yüklenmemiştir (çok büyük). Veri setini [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) adresinden indirebilirsiniz.

### 4. Frontend Bağımlılıklarını Yükleyin

```bash
cd frontend
npm install
cd ..
```

## Kullanım

### Eğitim (ViT)

ViT‑B/16 modelini eğitmek için:

```bash
python -m src.train_vit
```

Eğitim parametrelerini değiştirmek için `src/config.py` dosyasını düzenleyin.

Eğitim sonunda en iyi ViT modeli `flower_model_vit.pth` olarak proje köküne kaydedilir.

### Tahmin (CLI)

ViT modeliyle tahmin yapmak için:

```bash
# Tek görüntü
python -m src.predict_vit --image path/to/image.jpg

# Klasör
python -m src.predict_vit --directory path/to/images/

# TTA ile
python -m src.predict_vit --image path/to/image.jpg --tta
```

### Web Arayüzü (FastAPI + React)

#### Gemini API Key Kurulumu

Bakım önerileri için Gemini API kullanılmaktadır. API key'i şu şekilde ayarlayın:

**Windows PowerShell:**
```powershell
$env:GEMINI_API_KEY="your-api-key-here"
```

**Linux/Mac:**
```bash
export GEMINI_API_KEY="your-api-key-here"
```

API key'i [Google AI Studio](https://makersuite.google.com/app/apikey) adresinden ücretsiz alabilirsiniz.

#### Backend'i Başlatın

```bash
cd backend
uvicorn app.main:app --reload
```

Backend `http://localhost:8000` adresinde çalışacaktır.

**Not:** Gemini API key ayarlanmamışsa tahmin çalışır ancak bakım önerileri gösterilmez.

#### Frontend'i Başlatın

Yeni bir terminal açın:

```bash
cd frontend
npm run dev
```

Frontend `http://localhost:5173` adresinde çalışacaktır.

Tarayıcıdan `http://localhost:5173` adresine giderek arayüzü kullanabilirsiniz.

**Özellikler:**
- Çiçek fotoğrafı yükleme (drag & drop veya dosya seçme)
- Tahmin edilen çiçek ismini görüntüleme
- Gemini API ile otomatik bakım önerileri alma

## Yapılandırma

Tüm hyperparameter'lar `src/config.py` dosyasında merkezileştirilmiştir:

- `BATCH_SIZE`: Batch boyutu (varsayılan: 64)
- `NUM_EPOCHS`: Toplam epoch sayısı (varsayılan: 40)
- `CLASSIFIER_EPOCHS`, `LAST_BLOCKS_EPOCHS`, `FULL_MODEL_EPOCHS`: Kademeli fine-tuning epoch'ları
- `LEARNING_RATE`, `CLASSIFIER_LR`, `LAST_BLOCKS_LR`, `FULL_MODEL_LR`: Öğrenme oranları
- `MIXUP_ALPHA`: MixUp augmentation gücü (varsayılan: 0.2)
- `LABEL_SMOOTHING`: Label smoothing değeri (varsayılan: 0.1)
- `MODEL_PATH`: Varsayılan ViT checkpoint (`flower_model_vit.pth`)

## Proje Yapısı

```text
flower_classification/
├── src/                    # Python kaynak kodları
│   ├── __init__.py
│   ├── config.py          # Hyperparameter'lar
│   ├── model1.py          # ViT-B/16 model tanımı
│   ├── data_loader.py     # Veri yükleme
│   ├── train_vit.py       # Eğitim scripti
│   ├── predict_vit.py     # CLI tahmin scripti
│   └── class_names.py     # 102 çiçek sınıfı isimleri
├── backend/               # FastAPI backend
│   └── app/
│       ├── __init__.py
│       ├── main.py        # FastAPI uygulaması
│       ├── models.py      # Pydantic modelleri
│       └── dependencies.py # Model yükleme, Gemini API
├── frontend/              # React frontend
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── api/
│   │   │   └── client.js
│   │   ├── components/
│   │   │   ├── ImageUpload.jsx
│   │   │   └── PredictionResult.jsx
│   │   └── styles.css
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── data/                  # Veri seti (GitHub'a yüklenmez)
├── requirements.txt       # Python bağımlılıkları
├── .gitignore
└── README.md
```

## Model Detayları (ViT)

- **Backbone**: ViT‑B/16 (ImageNet‑1K pretrained)
- **Classifier**: Linear layer (`hidden_dim → 102`)
- **Optimizer**: AdamW (LR kademeli olarak düşürülüyor)
- **Loss**: CrossEntropyLoss (label_smoothing=0.1)
- **Scheduler**: CosineAnnealingLR (T_max=40, eta_min=1e-6)
- **Augmentation**:
  - Eğitim: RandomResizedCrop(224), RandomHorizontalFlip, MixUp
  - Validasyon/Tahmin: Resize(256) + CenterCrop(224)

## Teknolojiler

- **Backend**: FastAPI, PyTorch, Google Gemini API
- **Frontend**: React, Vite, Axios
- **Model**: Vision Transformer (ViT-B/16)
- **Dataset**: Oxford 102 Flowers

## Notlar

- İlk çalıştırmada ViT‑B/16 ağırlıkları otomatik olarak indirilir.
- GPU varsa otomatik kullanılır, yoksa CPU'da çalışır.
- Early stopping patience: 10 epoch.
- MixUp kullanıldığında train accuracy biraz yanıltıcı olabilir (normal).
- Veri seti ve model checkpoint dosyaları GitHub'a yüklenmemiştir (çok büyük).

## Lisans

Bu proje eğitim amaçlıdır.
