from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

FER2013_EMOTIONS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise"
}


def get_fer2013_transforms(img_size: tuple[int, int] = (112, 112)):
    train_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomAdjustSharpness(2),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2))  # Force local spatial feature learning
    ])

    test_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, test_transform


class FERSequenceDataset(datasets.ImageFolder):
    """
    Dataset wrapper returning tensor shaped (1, C, H, W) for LSTM sequential input compatibility.
    """
    def __getitem__(self, index: int):
        img, label = super().__getitem__(index)
        return img.unsqueeze(0), label


def get_fer2013_loaders(
    train_dir: str | Path,
    test_dir: str | Path,
    batch_size: int = 128,
    img_size: tuple[int, int] = (112, 112),
    num_workers: int = 4
) -> tuple[DataLoader, DataLoader]:
    train_tf, test_tf = get_fer2013_transforms(img_size)
    train_ds = FERSequenceDataset(str(train_dir), transform=train_tf)
    test_ds = FERSequenceDataset(str(test_dir), transform=test_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader
