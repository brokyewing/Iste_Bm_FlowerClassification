import os
import sys
from functools import lru_cache
from typing import Optional, Tuple

import torch
from PIL import Image

# Proje kökünü sys.path'e ekle ki src paketi import edilebilsin
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.config import MODEL_PATH, NUM_CLASSES  # type: ignore  # noqa: E402
from src.model1 import FlowerModelViT  # type: ignore  # noqa: E402
from src.class_names import labels  # type: ignore  # noqa: E402
from src.data_loader import get_inference_transform  # type: ignore  # noqa: E402


@lru_cache(maxsize=1)
def get_device() -> torch.device:
    """CUDA varsa GPU, yoksa CPU seç."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def get_model() -> torch.nn.Module:
    """Eğitilmiş ViT modelini yükle ve eval moduna al."""
    device = get_device()
    model = FlowerModelViT(num_classes=NUM_CLASSES).to(device)

    model_path = os.path.join(PROJECT_ROOT, MODEL_PATH)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {model_path}. "
            f"Lütfen önce python -m src.train_vit ile modeli eğitin."
        )

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@lru_cache(maxsize=1)
def get_transform():
    """Inference için kullanılan transform (validation ile aynı)."""
    return get_inference_transform()


def load_image_to_tensor(file) -> Tuple[torch.Tensor, Image.Image]:
    """Yüklenen dosyayı PIL Image ve model girişi olacak tensöre çevir."""
    image = Image.open(file).convert("RGB")
    transform = get_transform()
    tensor = transform(image).unsqueeze(0)  # [1, C, H, W]
    return tensor, image


def get_class_labels():
    """Sınıf isimlerini döndür."""
    return labels


def get_care_tips(flower_name: str, api_key: Optional[str]) -> Optional[str]:
    """
    Gemini API'den çiçek bakım önerileri al.
    
    Args:
        flower_name: Tahmin edilen çiçek ismi (örn: "rose", "tulip")
        api_key: Gemini API key (None ise None döner)
    
    Returns:
        Bakım önerisi metni veya None (hata durumunda veya API key yoksa)
    """
    if not api_key:
        return None
    
    try:
        # Yeni google-genai paketini kullan
        import google.genai as genai
        
        print(f"[DEBUG] Gemini API çağrısı başlatılıyor... Çiçek: {flower_name}")
        client = genai.Client(api_key=api_key)
        
        # gemini-2.5-flash modeli çalışıyor, direkt kullan
        working_model = 'gemini-2.5-flash'
        
        prompt_text = f"""Sen bir çiçek bakım uzmanısın. Aşağıdaki çiçek için kısa, pratik ve anlaşılır bakım önerileri ver.

Çiçek: {flower_name}

Lütfen şu konularda kısa bilgiler ver:
- Su ihtiyacı (ne sıklıkla, ne kadar)
- Güneş ışığı ihtiyacı
- Toprak tercihi
- Genel bakım ipuçları

Cevabı Türkçe, 3-4 cümle halinde, samimi ve anlaşılır bir dille yaz. Örnek: "Gül suyu sever, günde bir kez sulanmalıdır. Güneşli bir yerde yetiştirilmelidir. Toprağı nemli tutulmalı ama aşırı sulanmamalıdır."

Sadece bakım önerilerini yaz, başka açıklama ekleme."""
        
        # Yeni paket API'si - gemini-2.5-flash kullan
        response = client.models.generate_content(
            model=working_model,
            contents=prompt_text
        )
        
        result = response.text.strip()
        print(f"[DEBUG] Gemini API başarılı! Cevap uzunluğu: {len(result)} karakter")
        print(f"[DEBUG] Cevap (ilk 200 karakter): {result[:200]}")
        return result
    except Exception as e:
        print(f"[ERROR] Gemini API hatası: {e}")
        print(f"[ERROR] Hata tipi: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        return None

