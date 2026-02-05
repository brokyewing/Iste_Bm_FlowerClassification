"""
Configuration file for flower classification project (ViT-B/16).
Tüm hyperparameter'lar ve ayarlar burada merkezileştirilmiştir.
"""

# Model Configuration
NUM_CLASSES = 102
MODEL_NAME = "vit_b_16"  # ViT-B/16

# Training Configuration
BATCH_SIZE = 64
NUM_EPOCHS = 40  # Kademeli fine-tuning için artırıldı
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1

# Gradual Fine-tuning Stages
# Stage 1: Sadece classifier (epoch 1-10)
CLASSIFIER_EPOCHS = 10
CLASSIFIER_LR = 3e-4  # Classifier için LR

# Stage 2: Son 2 blok + classifier (epoch 11-25)
LAST_BLOCKS_EPOCHS = 15
LAST_BLOCKS_LR = 1e-4  # Backbone için daha düşük LR

# Stage 3: Tüm model (epoch 26-40)
FULL_MODEL_EPOCHS = 15
FULL_MODEL_LR = 5e-5  # Tüm model için en düşük LR

# Learning Rate Scheduler
USE_LR_SCHEDULER = True
LR_SCHEDULER_TYPE = "cosine"  # "cosine" or "plateau"
# CosineAnnealingLR parameters
COSINE_T_MAX = 40  # Maximum number of epochs (güncellendi)
COSINE_ETA_MIN = 1e-6  # Minimum learning rate
# ReduceLROnPlateau parameters
PLATEAU_FACTOR = 0.5  # Factor to reduce LR by
PLATEAU_PATIENCE = 3  # Number of epochs to wait before reducing LR
PLATEAU_MIN_LR = 1e-6

# Early Stopping
EARLY_STOPPING_PATIENCE = 10

# Data Augmentation
MIXUP_ALPHA = 0.2  # MixUp augmentation strength (0 = disabled)

# Paths
# ViT modeli için varsayılan checkpoint
MODEL_PATH = "flower_model_vit.pth"
DATA_DIR = "data"

# Device
USE_CUDA = True  # Will auto-detect if CUDA is available
