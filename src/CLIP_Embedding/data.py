import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# BYOL-style augmentation pipeline
def get_augmentation(image_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
    ])

def get_base_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),  # ✅ makes all images same size
        transforms.ToTensor(),
    ])
class ColonyDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.files = [
            os.path.join(root, f)
            for f in os.listdir(root)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img