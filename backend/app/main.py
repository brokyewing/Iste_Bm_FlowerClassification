import os
from typing import List

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .dependencies import (
    get_care_tips,
    get_class_labels,
    get_device,
    get_model,
    load_image_to_tensor,
)
from .models import ClassesResponse, ClassInfo, PredictResponse

app = FastAPI(
    title="Flower Classification API (ViT-B/16)",
    description="102 sınıflı çiçek sınıflandırma için ViT tabanlı FastAPI servisi.",
    version="1.0.0",
)


# Basit CORS ayarı – frontend URL'lerini burada güncelleyebilirsin
origins = [
    "http://localhost:5173",  # Vite varsayılan dev server
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/debug/api-key")
def debug_api_key():
    """API key'in okunup okunmadığını kontrol et."""
    api_key = os.getenv("GEMINI_API_KEY")
    return {
        "api_key_exists": api_key is not None,
        "api_key_length": len(api_key) if api_key else 0,
        "api_key_preview": f"{api_key[:10]}..." if api_key and len(api_key) > 10 else None,
    }


@app.get("/classes", response_model=ClassesResponse)
def get_classes():
    labels = get_class_labels()
    classes: List[ClassInfo] = [
        ClassInfo(index=i, name=name) for i, name in enumerate(labels)
    ]
    return ClassesResponse(classes=classes)


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen bir resim dosyası yükleyin.")

    try:
        tensor, _ = load_image_to_tensor(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Görüntü okunamadı: {e}")

    device = get_device()
    model = get_model()
    tensor = tensor.to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]  # [num_classes]

    labels = get_class_labels()
    _, top_indices = torch.topk(probabilities, 1)

    predicted_index = int(top_indices[0].item())
    predicted_class = labels[predicted_index]

    # Gemini API'den bakım önerileri al
    api_key = os.getenv("GEMINI_API_KEY")
    print(f"[DEBUG] API Key var mı: {api_key is not None}")
    print(f"[DEBUG] Tahmin edilen çiçek: {predicted_class}")
    care_tips = get_care_tips(predicted_class, api_key)
    print(f"[DEBUG] Bakım önerileri alındı mı: {care_tips is not None}")
    if care_tips:
        print(f"[DEBUG] Bakım önerileri (ilk 100 karakter): {care_tips[:100]}...")

    return PredictResponse(
        predicted_index=predicted_index,
        predicted_class=predicted_class,
        care_tips=care_tips,
    )

