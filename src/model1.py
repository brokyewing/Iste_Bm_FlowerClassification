import torch.nn as nn
from torchvision import models


class FlowerModelViT(nn.Module):
    """
    Vision Transformer (ViT-B/16) tabanlı çiçek sınıflandırma modeli.

    Yapı, mevcut EfficientNetV2-S tabanlı `FlowerModel` sınıfına benzer
    olacak şekilde tasarlanmıştır; böylece eğitim / inference kodunda
    minimum değişiklikle iki modeli de kullanabilirsin.
    """

    def __init__(self, num_classes: int = 102):
        super().__init__()

        # ViT-B/16 genelde ince taneli (fine-grained) sınıflandırmada güçlüdür
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        self.model = models.vit_b_16(weights=weights)

        # Önce tüm backbone'u dondur (warmup: sadece classifier eğitilecek)
        for p in self.model.parameters():
            p.requires_grad = False

        # Classifier (head) katmanını 102 sınıfa göre yeniden tanımla
        in_features = self.model.heads.head.in_features
        self.model.heads.head = nn.Linear(in_features, num_classes)

        # Varsayılan olarak sadece classifier/head eğitilebilir olsun
        for p in self.model.heads.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.model(x)

    def set_trainable_layers(self, stage: str = "classifier"):
        """
        Kademeli fine-tuning için eğitilebilir katmanları ayarla.

        Args:
            stage: "classifier", "last_blocks", "all"
                - "classifier": Sadece classifier (head) eğitilir
                - "last_blocks": Son 2 Transformer bloğu + classifier
                - "all": Tüm model eğitilir
        """
        # Önce tüm parametreleri dondur
        for p in self.model.parameters():
            p.requires_grad = False

        if stage == "classifier":
            # Sadece classifier (heads)
            for p in self.model.heads.parameters():
                p.requires_grad = True
            print("ViT fine-tuning stage: Sadece classifier (heads) eğitiliyor")

        elif stage == "last_blocks":
            # Son 2 Transformer bloğu + classifier
            # torchvision ViT: encoder.layers listesinde Transformer blokları var
            for block in self.model.encoder.layers[-2:]:
                for p in block.parameters():
                    p.requires_grad = True

            for p in self.model.heads.parameters():
                p.requires_grad = True

            print(
                "ViT fine-tuning stage: Son 2 Transformer bloğu + classifier eğitiliyor"
            )

        elif stage == "all":
            # Tüm ViT modelini eğitilebilir yap
            for p in self.model.parameters():
                p.requires_grad = True
            print("ViT fine-tuning stage: Tüm model eğitiliyor")

        # Eğitilebilir parametre sayısını raporla
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(
            f"ViT eğitilebilir parametreler: {trainable:,} / {total:,} "
            f"({100 * trainable / total:.2f}%)"
        )

