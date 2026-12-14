from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import torch

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def build_transforms(image_size=224, train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

def make_loaders(data_dir, image_size=224, batch_size=16, num_workers=2, seed=42):
    root = Path(data_dir)
    train_dir, val_dir, test_dir = root / "train", root / "val", root / "test"
    if not train_dir.exists():
        raise FileNotFoundError(f"Expected training directory: {train_dir}")

    train_ds = datasets.ImageFolder(train_dir, transform=build_transforms(image_size, True))
    class_names = train_ds.classes

    if val_dir.exists():
        val_ds = datasets.ImageFolder(val_dir, transform=build_transforms(image_size, False))
        if val_ds.classes != class_names:
            raise ValueError("Class folders must match in train/ and val/.")
    else:
        n_val = max(1, int(0.2 * len(train_ds)))
        n_train = len(train_ds) - n_val
        generator = torch.Generator().manual_seed(seed)
        train_ds, val_subset = random_split(train_ds, [n_train, n_val], generator=generator)
        # random_split retains the training transform; use deterministic validation transform
        base = datasets.ImageFolder(train_dir, transform=build_transforms(image_size, False))
        val_ds = torch.utils.data.Subset(base, val_subset.indices)

    test_ds = None
    if test_dir.exists():
        test_ds = datasets.ImageFolder(test_dir, transform=build_transforms(image_size, False))
        if test_ds.classes != class_names:
            raise ValueError("Class folders must match in train/ and test/.")

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common) if test_ds else None
    return train_loader, val_loader, test_loader, class_names
