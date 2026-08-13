from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CKPLUS_MAPPING = {
    'anger': 0,
    'disgust': 1,
    'fear': 2,
    'happy': 3,
    'sadness': 5,
    'surprise': 6
}


class CKPlusOptimized(datasets.ImageFolder):
    """
    Custom ImageFolder mapping CK+ class names directly to canonical 7-class FER IDs.
    """
    def __init__(self, root: str | Path, transform=None):
        super().__init__(str(root), transform=transform)
        self.mapping = CKPLUS_MAPPING
        new_samples = []
        for path, target in self.samples:
            class_name = self.classes[target]
            if class_name in self.mapping:
                new_samples.append((path, self.mapping[class_name]))
        self.samples = new_samples
        self.targets = [s[1] for s in new_samples]

    def __getitem__(self, index: int):
        img, label = super().__getitem__(index)
        return img.unsqueeze(0), label


def get_ckplus_transforms(
    img_size: tuple[int, int] = (112, 112),
    mean: list[float] = [0.512, 0.512, 0.512],
    std: list[float] = [0.251, 0.251, 0.251]
):
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_transform, val_transform


def get_ckplus_loaders(
    data_dir: str | Path,
    batch_size: int = 32,
    img_size: tuple[int, int] = (112, 112),
    train_ratio: float = 0.8,
    seed: int = 42,
    num_workers: int = 4
) -> tuple[DataLoader, DataLoader]:
    train_tf, val_tf = get_ckplus_transforms(img_size)

    full_ds = CKPlusOptimized(root=data_dir, transform=train_tf)
    val_raw_ds = CKPlusOptimized(root=data_dir, transform=val_tf)

    train_size = int(train_ratio * len(full_ds))
    val_size = len(full_ds) - train_size

    generator = torch.Generator().manual_seed(seed)
    train_ds, _ = random_split(full_ds, [train_size, val_size], generator=generator)
    _, val_ds = random_split(val_raw_ds, [train_size, val_size], generator=generator)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader
