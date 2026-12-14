"""Small Flower FedAvg simulation; run after installing requirements-federated.txt."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import flwr as fl
from model import FederatedCNN

def get_parameters(model):
    return [v.detach().cpu().numpy() for _, v in model.state_dict().items()]

def set_parameters(model, parameters):
    state = model.state_dict()
    keys = list(state.keys())
    new_state = {k: torch.tensor(v) for k, v in zip(keys, parameters)}
    model.load_state_dict(new_state, strict=True)

def train_local(model, loader, epochs, device):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()

class Client(fl.client.NumPyClient):
    def __init__(self, model, loader, device):
        self.model, self.loader, self.device = model, loader, device
    def get_parameters(self, config):
        return get_parameters(self.model)
    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        train_local(self.model, self.loader, int(config.get("local_epochs", 1)), self.device)
        return get_parameters(self.model), len(self.loader.dataset), {}
    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.eval()
        loss_fn = nn.CrossEntropyLoss()
        total_loss, correct, count = 0.0, 0, 0
        with torch.no_grad():
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                total_loss += loss_fn(logits, y).item() * y.size(0)
                correct += (logits.argmax(1) == y).sum().item()
                count += y.size(0)
        return total_loss / max(count, 1), count, {"accuracy": correct / max(count, 1)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/alzheimer_mri/train")
    p.add_argument("--clients", type=int, default=3)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])
    ds = datasets.ImageFolder(args.data_dir, transform=tfm)
    if len(ds) < args.clients:
        raise ValueError("Not enough training images for requested clients.")
    indices = np.array_split(np.random.default_rng(42).permutation(len(ds)), args.clients)
    partitions = [DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=True) for idx in indices]
    model = FederatedCNN(len(ds.classes)).to(device)

    def client_fn(cid):
        local_model = FederatedCNN(len(ds.classes)).to(device)
        return Client(local_model, partitions[int(cid)], device).to_client()

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=args.clients,
        min_evaluate_clients=args.clients, min_available_clients=args.clients,
        on_fit_config_fn=lambda rnd: {"local_epochs": args.local_epochs},
        initial_parameters=fl.common.ndarrays_to_parameters(get_parameters(model)),
    )
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

if __name__ == "__main__":
    main()
