import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ViT modeli ve data loader
try:
    from .model1 import FlowerModelViT
    from .data_loader import create_dataloaders
    from .config import (
        BATCH_SIZE,
        NUM_EPOCHS,
        LEARNING_RATE,
        WEIGHT_DECAY,
        LABEL_SMOOTHING,
        USE_LR_SCHEDULER,
        LR_SCHEDULER_TYPE,
        COSINE_T_MAX,
        COSINE_ETA_MIN,
        PLATEAU_FACTOR,
        PLATEAU_PATIENCE,
        PLATEAU_MIN_LR,
        EARLY_STOPPING_PATIENCE,
        MIXUP_ALPHA,
        NUM_CLASSES,
        USE_CUDA,
        CLASSIFIER_EPOCHS,
        CLASSIFIER_LR,
        LAST_BLOCKS_EPOCHS,
        LAST_BLOCKS_LR,
        FULL_MODEL_EPOCHS,
        FULL_MODEL_LR,
    )
except ImportError:
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.model1 import FlowerModelViT
    from src.data_loader import create_dataloaders
    from src.config import (
        BATCH_SIZE,
        NUM_EPOCHS,
        LEARNING_RATE,
        WEIGHT_DECAY,
        LABEL_SMOOTHING,
        USE_LR_SCHEDULER,
        LR_SCHEDULER_TYPE,
        COSINE_T_MAX,
        COSINE_ETA_MIN,
        PLATEAU_FACTOR,
        PLATEAU_PATIENCE,
        PLATEAU_MIN_LR,
        EARLY_STOPPING_PATIENCE,
        MIXUP_ALPHA,
        NUM_CLASSES,
        USE_CUDA,
        CLASSIFIER_EPOCHS,
        CLASSIFIER_LR,
        LAST_BLOCKS_EPOCHS,
        LAST_BLOCKS_LR,
        FULL_MODEL_EPOCHS,
        FULL_MODEL_LR,
    )

from sklearn.metrics import f1_score, confusion_matrix
import seaborn as sns


# ViT modeli için ayrı checkpoint adı
VIT_MODEL_PATH = "flower_model_vit.pth"


def mixup_data(x, y, alpha=0.2):
    """MixUp augmentation."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def load_or_initialize_model(model, device, model_path=VIT_MODEL_PATH):
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state, strict=True)
        print("ViT modeli başarıyla yüklendi.")
    else:
        print("Kaydedilmiş ViT modeli bulunamadı. Yeni ViT modeli oluşturuluyor.")
    return model


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    model_path=VIT_MODEL_PATH,
    mixup_alpha=0.2,
    start_epoch=0,
    best_val_accuracy=0.0,
):
    """
    ViT modeli eğitimi.

    Args:
        start_epoch: Başlangıç epoch numarası (kademeli fine-tuning için)
        best_val_accuracy: Önceki stage'den gelen en iyi accuracy
    Returns:
        best_val_accuracy: Bu stage'deki en iyi validation accuracy
    """
    train_accuracies = []
    val_accuracies = []
    f1_scores = []
    patience = EARLY_STOPPING_PATIENCE
    patience_counter = 0

    for epoch in range(num_epochs):
        current_epoch = start_epoch + epoch + 1
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).long()

            # MixUp (eğer alpha > 0 ise)
            if mixup_alpha > 0:
                inputs, y_a, y_b, lam = mixup_data(inputs, labels, alpha=mixup_alpha)
            else:
                y_a, y_b, lam = labels, labels, 1.0

            optimizer.zero_grad()
            outputs = model(inputs)

            if mixup_alpha > 0:
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)

        train_accuracy = 100 * correct_train / total_train
        train_accuracies.append(train_accuracy)
        print(
            f"[ViT] Epoch {current_epoch}/{NUM_EPOCHS}, "
            f"Loss: {running_loss/len(train_loader):.4f}, "
            f"Eğitim Doğruluğu: {train_accuracy:.2f}%"
        )

        model.eval()
        correct_val = 0
        total_val = 0
        all_labels = []
        all_predictions = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())

        val_accuracy = 100 * correct_val / total_val
        val_accuracies.append(val_accuracy)
        f1 = f1_score(all_labels, all_predictions, average="weighted")
        f1_scores.append(f1)
        print(f"[ViT] Doğrulama Doğruluğu: {val_accuracy:.2f}%, F1 Score: {f1:.2f}")

        # Learning rate scheduler step
        if scheduler is not None:
            if LR_SCHEDULER_TYPE == "plateau":
                scheduler.step(val_accuracy)  # ReduceLROnPlateau
            else:
                scheduler.step()  # CosineAnnealingLR
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"[ViT] Öğrenme Oranı: {current_lr:.6f}")
        else:
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"[ViT] Öğrenme Oranı: {current_lr:.6f}")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), model_path)
            print(f"[ViT] En iyi model kaydedildi. Epoch {epoch + 1}")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"[ViT] Erken durdurma sayacı: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print("[ViT] Erken durdurma tetiklendi.")
            break

    plot_results(train_accuracies, val_accuracies, f1_scores)
    return best_val_accuracy


def plot_results(train_accuracies, val_accuracies, f1_scores):
    epochs = range(1, len(train_accuracies) + 1)
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_accuracies, label="Eğitim Doğruluğu")
    plt.plot(epochs, val_accuracies, label="Doğrulama Doğruluğu")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("ViT Eğitim ve Doğrulama Doğruluğu")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, f1_scores, label="F1 Score")
    plt.xlabel("Epochs")
    plt.ylabel("F1 Score")
    plt.title("ViT F1 Score Over Epochs")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_confusion_matrix(all_labels, all_predictions, class_names, save_path=None):
    """Confusion matrix çiz (ViT modeli için)."""
    cm = confusion_matrix(all_labels, all_predictions)

    # Sadece ilk 20 sınıfı göster (102 çok büyük)
    if len(class_names) > 20:
        print(
            f"Not: Confusion matrix'te sadece ilk 20 sınıf gösteriliyor "
            f"(toplam {len(class_names)} sınıf)"
        )
        cm = cm[:20, :20]
        class_names_display = class_names[:20]
    else:
        class_names_display = class_names

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names_display,
        yticklabels=class_names_display,
        cbar_kws={"label": "Örnek Sayısı"},
    )
    plt.title("ViT Confusion Matrix")
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"ViT confusion matrix kaydedildi: {save_path}")
    plt.show()


if __name__ == "__main__":
    # Config'den parametreleri al
    device = torch.device(
        "cuda" if (torch.cuda.is_available() and USE_CUDA) else "cpu"
    )
    print(f"[ViT] Eğitim cihazı: {device}")
    print(f"[ViT] Batch size: {BATCH_SIZE}, Toplam Epochs: {NUM_EPOCHS}")
    print("ViT için Kademeli Fine-tuning Stratejisi:")
    print(
        f"  Stage 1 (Epoch 1-{CLASSIFIER_EPOCHS}): "
        f"Sadece classifier, LR={CLASSIFIER_LR}"
    )
    print(
        f"  Stage 2 (Epoch {CLASSIFIER_EPOCHS+1}-"
        f"{CLASSIFIER_EPOCHS+LAST_BLOCKS_EPOCHS}): "
        f"Son 2 blok + classifier, LR={LAST_BLOCKS_LR}"
    )
    print(
        f"  Stage 3 (Epoch {CLASSIFIER_EPOCHS+LAST_BLOCKS_EPOCHS+1}-"
        f"{NUM_EPOCHS}): Tüm model, LR={FULL_MODEL_LR}"
    )
    print(f"Label smoothing: {LABEL_SMOOTHING}, MixUp alpha: {MIXUP_ALPHA}")
    print(
        f"LR Scheduler: {USE_LR_SCHEDULER} "
        f"({LR_SCHEDULER_TYPE if USE_LR_SCHEDULER else 'None'})"
    )
    print("=" * 60)

    train_loader, val_loader, test_loader = create_dataloaders(BATCH_SIZE)

    assert train_loader is not None, "Eğitim veri seti oluşturulamadı."
    assert val_loader is not None, "Doğrulama veri seti oluşturulamadı."
    assert test_loader is not None, "Test veri seti oluşturulamadı."

    model = FlowerModelViT(num_classes=NUM_CLASSES).to(device)
    model = load_or_initialize_model(model, device, VIT_MODEL_PATH)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # Kademeli fine-tuning stratejisi
    best_val_accuracy = 0.0
    current_epoch = 0

    # Stage 1: Sadece classifier
    print("\n" + "=" * 60)
    print(
        f"[ViT] STAGE 1: Sadece Classifier "
        f"(Epoch {current_epoch+1}-{CLASSIFIER_EPOCHS})"
    )
    print("=" * 60)
    model.set_trainable_layers("classifier")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=CLASSIFIER_LR, weight_decay=WEIGHT_DECAY
    )

    if USE_LR_SCHEDULER and LR_SCHEDULER_TYPE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CLASSIFIER_EPOCHS, eta_min=COSINE_ETA_MIN
        )
    else:
        scheduler = None

    best_val_accuracy = train_model(
        model,
        train_loader,
        val_loader,
        device,
        criterion,
        optimizer,
        scheduler,
        CLASSIFIER_EPOCHS,
        VIT_MODEL_PATH,
        MIXUP_ALPHA,
        start_epoch=current_epoch,
        best_val_accuracy=best_val_accuracy,
    )
    current_epoch += CLASSIFIER_EPOCHS

    # Stage 2: Son 2 blok + classifier
    print("\n" + "=" * 60)
    print(
        f"[ViT] STAGE 2: Son 2 Blok + Classifier "
        f"(Epoch {current_epoch+1}-{current_epoch+LAST_BLOCKS_EPOCHS})"
    )
    print("=" * 60)
    model.set_trainable_layers("last_blocks")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=LAST_BLOCKS_LR, weight_decay=WEIGHT_DECAY
    )

    if USE_LR_SCHEDULER and LR_SCHEDULER_TYPE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=LAST_BLOCKS_EPOCHS, eta_min=COSINE_ETA_MIN
        )
    else:
        scheduler = None

    best_val_accuracy = train_model(
        model,
        train_loader,
        val_loader,
        device,
        criterion,
        optimizer,
        scheduler,
        LAST_BLOCKS_EPOCHS,
        VIT_MODEL_PATH,
        MIXUP_ALPHA,
        start_epoch=current_epoch,
        best_val_accuracy=best_val_accuracy,
    )
    current_epoch += LAST_BLOCKS_EPOCHS

    # Stage 3: Tüm model
    print("\n" + "=" * 60)
    print(f"[ViT] STAGE 3: Tüm Model (Epoch {current_epoch+1}-{NUM_EPOCHS})")
    print("=" * 60)
    model.set_trainable_layers("all")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=FULL_MODEL_LR, weight_decay=WEIGHT_DECAY
    )

    if USE_LR_SCHEDULER and LR_SCHEDULER_TYPE == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=FULL_MODEL_EPOCHS, eta_min=COSINE_ETA_MIN
        )
    else:
        scheduler = None

    best_val_accuracy = train_model(
        model,
        train_loader,
        val_loader,
        device,
        criterion,
        optimizer,
        scheduler,
        FULL_MODEL_EPOCHS,
        VIT_MODEL_PATH,
        MIXUP_ALPHA,
        start_epoch=current_epoch,
        best_val_accuracy=best_val_accuracy,
    )

    print("\n" + "=" * 60)
    print(
        f"[ViT] Eğitim tamamlandı! En iyi validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )
    print("=" * 60)

    # Test evaluation
    print("\n" + "=" * 60)
    print("[ViT] Test seti değerlendirmesi başlıyor...")
    print("=" * 60)

    model.eval()
    correct_test = 0
    total_test = 0
    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device).long()
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct_test += (predicted == labels).sum().item()
            total_test += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    test_accuracy = 100 * correct_test / total_test
    test_f1 = f1_score(all_labels, all_predictions, average="weighted")

    print(f"[ViT] Test Doğruluğu: {test_accuracy:.2f}%")
    print(f"[ViT] Test F1 Score: {test_f1:.4f}")
    print(f"[ViT] Unique predictions: {len(set(all_predictions))}")
    print(f"[ViT] Unique labels: {len(set(all_labels))}")

    # Confusion matrix
    try:
        from src.class_names import labels as class_names
    except ImportError:
        import sys

        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from src.class_names import labels as class_names

    print("\n[ViT] Confusion matrix çiziliyor...")
    plot_confusion_matrix(
        all_labels, all_predictions, class_names, save_path="confusion_matrix_vit.png"
    )

