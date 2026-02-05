import os
import scipy.io
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

DATA_DIR = "data"
LABELS_PATH = os.path.join(DATA_DIR, "imagelabels.mat")
SETID_PATH = os.path.join(DATA_DIR, "setid.mat")
TRAIN_PATH = os.path.join(DATA_DIR, "sorted", "train")
VAL_PATH = os.path.join(DATA_DIR, "sorted", "valid")
TEST_PATH = os.path.join(DATA_DIR, "sorted", "test")

def load_class_names():
    """
    Robust import so this file works when executed via:
    - python -m src.data_loader
    - python src/data_loader.py
    """
    try:
        from .class_names import labels
    except ImportError:
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from src.class_names import labels
    return labels

def load_labels_and_sets():
    labels_data = scipy.io.loadmat(LABELS_PATH)
    image_labels = labels_data['labels'][0]

    setid_data = scipy.io.loadmat(SETID_PATH)
    train_ids = setid_data['trnid'][0]
    val_ids = setid_data['valid'][0]
    test_ids = setid_data['tstid'][0]

    return image_labels, train_ids, val_ids, test_ids

class FlowerDataset(Dataset):
    def __init__(self, image_ids, labels, data_dir, transform=None, class_names=None):
        self.image_ids = image_ids
        self.labels = labels
        self.data_dir = data_dir
        self.transform = transform
        self.class_names = class_names

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        image_path = os.path.join(self.data_dir, f"image_{img_id:05d}.jpg")
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"{image_path} dosyası bulunamadı.")
        
        image = Image.open(image_path).convert("RGB")
        # MATLAB labels are 1-based; convert to 0-based Python int for consistency
        label = int(self.labels[img_id - 1] - 1)

        if self.transform:
            image = self.transform(image)

        return image, label

def get_train_transform():
    return transforms.Compose([
        # More standard augmentation ranges (prevents extreme aspect-ratio distortion)
        transforms.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3/4, 4/3)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_inference_transform():
    """Yeni görüntüler için inference transform (validation ile aynı)."""
    return get_val_transform()

def create_dataloaders(batch_size=100):
    image_labels, train_ids, val_ids, test_ids = load_labels_and_sets()
    class_names = load_class_names()

    train_transform = get_train_transform()
    val_transform = get_val_transform()

    train_dataset = FlowerDataset(train_ids, image_labels, TRAIN_PATH, transform=train_transform, class_names=class_names)
    val_dataset = FlowerDataset(val_ids, image_labels, VAL_PATH, transform=val_transform, class_names=class_names)
    test_dataset = FlowerDataset(test_ids, image_labels, TEST_PATH, transform=val_transform, class_names=class_names)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    try:
        train_loader, val_loader, test_loader = create_dataloaders()
        print("Dataloader oluşturuldu.")
        assert train_loader is not None, "Eğitim veri seti oluşturulamadi."
        assert val_loader is not None, "Doğrulama veri seti oluşturulamadi."
        assert test_loader is not None, "Test veri seti oluşturulamadi."
    except FileNotFoundError as e:
        print(e)
    except ImportError as e:
        print(e)