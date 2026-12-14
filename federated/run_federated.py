"""FedAvg simulation using the same EfficientNet-B0 + CBAM architecture as app.py."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score

from src.cbam_inference import CLASS_NAMES, EfficientNet_CBAM

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def normalize_class_name(name):
    key = "".join(ch.lower() for ch in name if ch.isalnum())
    aliases = {
        "milddemented": "Mild_Demented",
        "moderatedemented": "Moderate_Demented",
        "nondemented": "Non_Demented",
        "verymilddemented": "Very_Mild_Demented",
    }
    return aliases.get(key)

class MRIImages(Dataset):
    def __init__(self, root, train=False):
        tfm = [transforms.Resize((224, 224))]
        if train:
            tfm.append(transforms.RandomRotation(5))
        tfm.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.ds = datasets.ImageFolder(root, transform=transforms.Compose(tfm))
        normalized = {name: normalize_class_name(name) for name in self.ds.classes}
        if None in normalized.values() or set(normalized.values()) != set(CLASS_NAMES):
            raise ValueError(
                f"Expected four classes (underscores optional): {CLASS_NAMES}; found {self.ds.classes}"
            )
        self.mapping = {
            self.ds.class_to_idx[name]: CLASS_NAMES.index(normalized[name])
            for name in self.ds.classes
        }
        self.targets = [self.mapping[y] for y in self.ds.targets]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        image, original_label = self.ds[index]
        return image, self.mapping[original_label]

def stratified_split(targets, fraction, seed):
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    labels = np.asarray(targets)
    for class_id in np.unique(labels):
        indices = np.where(labels == class_id)[0]
        rng.shuffle(indices)
        n_val = min(max(1, int(round(len(indices) * fraction))), len(indices) - 1) if len(indices) > 1 else 0
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices

def dirichlet_partitions(targets, clients, alpha, seed, min_size):
    rng = np.random.default_rng(seed)
    labels = np.asarray(targets)
    for _ in range(100):
        partitions = [[] for _ in range(clients)]
        for class_id in np.unique(labels):
            indices = np.where(labels == class_id)[0]
            rng.shuffle(indices)
            proportions = rng.dirichlet(np.repeat(alpha, clients))
            cuts = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
            for client_id, chunk in enumerate(np.split(indices, cuts)):
                partitions[client_id].extend(chunk.tolist())
        if min(map(len, partitions)) >= min_size:
            for part in partitions:
                rng.shuffle(part)
            return partitions
    raise ValueError("Client partitions too small. Reduce clients/min-client-size or increase Dirichlet alpha.")

def fedavg(client_states, client_sizes):
    total = float(sum(client_sizes))
    result = {}
    for key in client_states[0]:
        tensors = [state[key] for state in client_states]
        if torch.is_floating_point(tensors[0]):
            value = torch.zeros_like(tensors[0], dtype=torch.float64)
            for tensor, size in zip(tensors, client_sizes):
                value += tensor.double() * (size / total)
            result[key] = value.to(tensors[0].dtype)
        else:
            result[key] = torch.stack(tensors).max(dim=0).values
    return result

def configure_finetuning(model):
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    for layer in (model.cbam, model.fc):
        for parameter in layer.parameters():
            parameter.requires_grad = True

def train_client(global_state, dataset, indices, args, device):
    model = EfficientNet_CBAM(num_classes=len(CLASS_NAMES), dropout=0.4).to(device)
    model.load_state_dict(global_state, strict=True)
    configure_finetuning(model)
    model.train()
    loader = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    total_loss, samples_seen = 0.0, 0
    for _ in range(args.local_epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            samples_seen += labels.size(0)
    return (
        {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        len(indices),
        total_loss / max(samples_seen, 1),
    )

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    targets, predictions = [], []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    return {
        "val_loss": loss_sum / max(len(targets), 1),
        "val_accuracy": accuracy_score(targets, predictions),
        "val_macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "validation_samples": len(targets),
    }

def resolve_dataset_root(root):
    root = Path(root)
    if (root / "train").is_dir():
        train_root = root / "train"
        validation_root = root / "val" if (root / "val").is_dir() else None
        return train_root, validation_root
    candidates = [root / "AugmentedAlzheimerDataset", root / "OriginalDataset", root]
    candidates.extend(path for path in root.iterdir() if path.is_dir())
    expected = set(CLASS_NAMES)
    for candidate in candidates:
        if candidate.is_dir():
            folders = {normalize_class_name(path.name) for path in candidate.iterdir() if path.is_dir()}
            if folders == expected:
                return candidate, None
    raise FileNotFoundError(
        f"Could not locate the four class folders under {root}. "
        "Expected AugmentedAlzheimerDataset/MildDemented etc."
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--initial-checkpoint", default="artifacts/best_model.pth")
    parser.add_argument("--output-dir", default="artifacts/federated")
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-client-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.clients < 2 or args.rounds < 1 or args.local_epochs < 1 or args.dirichlet_alpha <= 0:
        parser.error("Invalid clients, rounds, local epochs or Dirichlet alpha.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_root, validation_root = resolve_dataset_root(args.data_dir)
    train_dataset = MRIImages(train_root, train=True)
    if validation_root:
        validation_dataset = MRIImages(validation_root, train=False)
        train_indices = list(range(len(train_dataset)))
        validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=device.type == "cuda"
        )
    else:
        train_indices, validation_indices = stratified_split(
            train_dataset.targets, args.validation_fraction, args.seed
        )
        validation_dataset = MRIImages(train_root, train=False)
        validation_loader = DataLoader(
            Subset(validation_dataset, validation_indices),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=device.type == "cuda"
        )

    client_labels = [train_dataset.targets[index] for index in train_indices]
    client_parts = dirichlet_partitions(
        client_labels, args.clients, args.dirichlet_alpha, args.seed, args.min_client_size
    )
    client_parts = [[train_indices[index] for index in part] for part in client_parts]
    for client_id, indices in enumerate(client_parts):
        counts = np.bincount([train_dataset.targets[index] for index in indices], minlength=4)
        print(f"Client {client_id + 1}: {len(indices)} images; class counts={counts.tolist()}")

    checkpoint = Path(args.initial_checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Initial checkpoint missing: {checkpoint}. Upload/copy best_model.pth to artifacts/."
        )
    model = EfficientNet_CBAM(num_classes=len(CLASS_NAMES), dropout=0.4).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    global_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_accuracy = [], -1.0
    for round_number in range(1, args.rounds + 1):
        states, sizes, losses = [], [], []
        for client_id, indices in enumerate(client_parts):
            client_state, size, local_loss = train_client(global_state, train_dataset, indices, args, device)
            states.append(client_state)
            sizes.append(size)
            losses.append(local_loss)
            print(
                f"Round {round_number}/{args.rounds} | Client {client_id + 1}/{args.clients} "
                f"| samples={size} | local_loss={local_loss:.4f}"
            )
        global_state = fedavg(states, sizes)
        model.load_state_dict(global_state, strict=True)
        metrics = evaluate(model, validation_loader, device)
        row = {
            "round": round_number,
            "mean_client_loss": float(np.average(losses, weights=sizes)),
            **metrics,
        }
        history.append(row)
        print("Global validation:", json.dumps(row))
        if metrics["val_accuracy"] > best_accuracy:
            best_accuracy = metrics["val_accuracy"]
            torch.save(global_state, output_dir / "federated_best_model.pth")

    summary = {
        "method": "FedAvg",
        "architecture": "EfficientNet-B0 + CBAM",
        "class_names": CLASS_NAMES,
        "clients": args.clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "dirichlet_alpha": args.dirichlet_alpha,
        "validation_source": str(validation_root or "stratified holdout from training folder"),
        "history": history,
    }
    (output_dir / "federated_metrics.json").write_text(json.dumps(summary, indent=2))
    with (output_dir / "round_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print("Saved federated checkpoint and per-round metrics in", output_dir)

if __name__ == "__main__":
    main()
