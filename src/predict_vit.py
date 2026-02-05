"""
ViT-B/16 tabanlı model ile yeni görüntüler için tahmin scripti.
Eğitilmiş ViT modelini kullanarak tek bir görüntü veya klasördeki tüm
görüntüleri tahmin eder.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse
import numpy as np

# Robust imports
try:
    from .model1 import FlowerModelViT
    from .class_names import labels
    from .config import NUM_CLASSES
    from .data_loader import get_inference_transform
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.model1 import FlowerModelViT
    from src.class_names import labels
    from src.config import NUM_CLASSES
    from src.data_loader import get_inference_transform

# ViT checkpoint dosya adı (train_vit.py ile aynı olmalı)
VIT_MODEL_PATH = "flower_model_vit.pth"


def load_model(model_path, device, num_classes=102):
    """Eğitilmiş ViT modelini yükle."""
    model = FlowerModelViT(num_classes=num_classes).to(device)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"ViT model dosyası bulunamadı: {model_path}\n"
            f"Önce ViT modelini eğitmek için: python -m src.train_vit"
        )

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"ViT modeli başarıyla yüklendi: {model_path}")
    return model


def get_tta_transforms():
    """TTA için farklı transformasyonlar oluştur (ViT ile uyumlu)."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    tta_transforms = [
        # Orijinal (CenterCrop)
        transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]
        ),
        # Yatay çevrilmiş
        transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                normalize,
            ]
        ),
    ]

    return tta_transforms


def apply_five_crop(image, size=224):
    """FiveCrop uygula ve tensor'a çevir."""
    resize = transforms.Resize(256)
    five_crop = transforms.FiveCrop(size)
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    image = resize(image)
    crops = five_crop(image)  # Tuple of 5 PIL Images
    crops_tensor = torch.stack([normalize(to_tensor(crop)) for crop in crops])
    return crops_tensor


def predict_image_with_tta(model, image_path, device, base_transform, top_k=5):
    """
    ViT ile TTA (Test Time Augmentation) kullanarak tahmin yap.
    """
    # Görüntüyü yükle
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Görüntü yüklenemedi {image_path}: {e}")

    tta_transforms = get_tta_transforms()
    all_probabilities = []

    # Her TTA transformasyonu için tahmin yap
    with torch.no_grad():
        # 1. Orijinal (CenterCrop)
        img_tensor = tta_transforms[0](image).unsqueeze(0).to(device)
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        all_probabilities.append(probs)

        # 2. Yatay çevrilmiş
        img_tensor = tta_transforms[1](image).unsqueeze(0).to(device)
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        all_probabilities.append(probs)

        # 3. FiveCrop (5 farklı crop: 4 köşe + merkez)
        five_crops = apply_five_crop(image, size=224)  # Shape: [5, 3, 224, 224]
        five_crops = five_crops.to(device)
        outputs = model(five_crops)  # Batch of 5
        probs = F.softmax(outputs, dim=1)
        # Her crop için ayrı probability var, ortalamasını al
        probs_mean = probs.mean(dim=0, keepdim=True)
        all_probabilities.append(probs_mean)

    # Tüm probability'leri birleştir (soft voting - ortalama)
    averaged_probs = torch.stack(all_probabilities).mean(dim=0).squeeze(0)

    # En yüksek olasılıklı sınıfı bul
    confidence, predicted_idx = torch.max(averaged_probs, 0)
    confidence = confidence.item()
    predicted_idx = predicted_idx.item()

    # Top-k tahminleri al
    top_k_probs, top_k_indices = torch.topk(
        averaged_probs, min(top_k, len(labels)), dim=0
    )
    top_k_predictions = [
        (labels[idx], prob.item())
        for idx, prob in zip(
            top_k_indices.cpu().numpy(), top_k_probs.cpu().numpy()
        )
    ]

    predicted_class_name = labels[predicted_idx]

    return predicted_class_name, confidence, top_k_predictions


def predict_image(model, image_path, device, transform, top_k=5, use_tta=False):
    """
    Tek bir görüntü için ViT ile tahmin yap.
    """
    if use_tta:
        return predict_image_with_tta(
            model, image_path, device, transform, top_k
        )

    # Normal tahmin (TTA olmadan)
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Görüntü yüklenemedi {image_path}: {e}")

    image_tensor = transform(image).unsqueeze(0).to(device)

    # Tahmin yap
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()

    # Top-k tahminleri al
    top_k_probs, top_k_indices = torch.topk(
        probabilities, min(top_k, len(labels)), dim=1
    )
    top_k_predictions = [
        (labels[idx], prob.item())
        for idx, prob in zip(
            top_k_indices[0].cpu().numpy(), top_k_probs[0].cpu().numpy()
        )
    ]

    predicted_class_name = labels[predicted_idx]

    return predicted_class_name, confidence, top_k_predictions


def predict_directory(model, directory_path, device, transform, top_k=5, use_tta=False):
    """Bir klasördeki tüm görüntüleri ViT ile tahmin et."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    image_files = [
        f
        for f in os.listdir(directory_path)
        if os.path.splitext(f.lower())[1] in image_extensions
    ]

    if not image_files:
        print(f"Klasörde görüntü dosyası bulunamadı: {directory_path}")
        return

    results = []
    for image_file in image_files:
        image_path = os.path.join(directory_path, image_file)
        try:
            predicted_class, confidence, top_k_preds = predict_image(
                model, image_path, device, transform, top_k, use_tta
            )
            results.append((image_file, predicted_class, confidence, top_k_preds))
        except Exception as e:
            print(f"Hata ({image_file}): {e}")
            results.append((image_file, None, None, None))

    return results


def main():
    parser = argparse.ArgumentParser(description="ViT ile çiçek sınıflandırma tahmini")
    parser.add_argument(
        "--image",
        type=str,
        help="Tahmin edilecek tek bir görüntü dosyası yolu",
    )
    parser.add_argument(
        "--directory",
        type=str,
        help="Tahmin edilecek görüntülerin bulunduğu klasör yolu",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=VIT_MODEL_PATH,
        help=f"ViT model dosyası yolu (varsayılan: {VIT_MODEL_PATH})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Gösterilecek en yüksek k tahmin (varsayılan: 5)",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Test Time Augmentation kullan (daha yavaş ama daha doğru)",
    )

    args = parser.parse_args()

    if not args.image and not args.directory:
        parser.print_help()
        print("\nÖrnek kullanım:")
        print("  python -m src.predict_vit --image path/to/image.jpg")
        print("  python -m src.predict_vit --image path/to/image.jpg --tta  # TTA ile")
        print("  python -m src.predict_vit --directory path/to/images/")
        return

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ViT] Cihaz: {device}")

    # Model yükle
    model = load_model(args.model, device, NUM_CLASSES)

    # Transform (inference için - validation ile aynı preprocessing)
    transform = get_inference_transform()

    # TTA bilgisi
    if args.tta:
        print(
            "[ViT] TTA (Test Time Augmentation) aktif - "
            "daha yavaş ama daha doğru tahminler"
        )

    # Tahmin yap
    if args.image:
        # Tek görüntü
        if not os.path.exists(args.image):
            print(f"Görüntü bulunamadı: {args.image}")
            return

        predicted_class, confidence, top_k_preds = predict_image(
            model, args.image, device, transform, args.top_k, use_tta=args.tta
        )

        print(f"\n{'='*60}")
        print(f"Görüntü: {args.image}")
        print(f"[ViT] Tahmin: {predicted_class}")
        print(f"[ViT] Güven: {confidence*100:.2f}%")
        print(f"\n[ViT] Top-{args.top_k} Tahminler:")
        for i, (class_name, prob) in enumerate(top_k_preds, 1):
            print(f"  {i}. {class_name}: {prob*100:.2f}%")
        print(f"{'='*60}")

    elif args.directory:
        # Klasör
        if not os.path.exists(args.directory):
            print(f"Klasör bulunamadı: {args.directory}")
            return

        results = predict_directory(
            model, args.directory, device, transform, args.top_k, use_tta=args.tta
        )

        print(f"\n{'='*60}")
        print(f"[ViT] Klasör: {args.directory}")
        print(f"[ViT] Toplam {len(results)} görüntü işlendi\n")

        for image_file, predicted_class, confidence, top_k_preds in results:
            if predicted_class is not None:
                print(f"{image_file}:")
                print(
                    f"  [ViT] Tahmin: {predicted_class} "
                    f"(Güven: {confidence*100:.2f}%)"
                )
                if args.top_k > 1:
                    print(f"  [ViT] Top-{args.top_k}:")
                    for i, (class_name, prob) in enumerate(top_k_preds[:3], 1):
                        print(f"    {i}. {class_name}: {prob*100:.2f}%")
                print()
        print(f"{'='*60}")


if __name__ == "__main__":
    main()