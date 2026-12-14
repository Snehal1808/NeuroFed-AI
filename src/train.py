import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from src.data import make_loaders
from src.models import TransferModel

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def run_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/alzheimer_mri")
    p.add_argument("--model", choices=["densenet121", "efficientnet_b0"], default="densenet121")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--use-cbam", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="artifacts")
    args = p.parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, classes = make_loaders(
        args.data_dir, args.image_size, args.batch_size, seed=args.seed
    )
    model = TransferModel(len(classes), args.model, args.use_cbam, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, count, correct = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)

        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        train_loss, train_acc = running / max(count, 1), correct / max(count, 1)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(row)
        print(row)

        if val_loss < best:
            best = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "class_names": classes,
                "architecture": args.model,
                "use_cbam": args.use_cbam,
                "image_size": args.image_size,
            }, out / "best_model.pth")

    (out / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"Best checkpoint saved to {out / 'best_model.pth'}")

if __name__ == "__main__":
    main()
