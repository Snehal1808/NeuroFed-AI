import argparse, json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from src.data import make_loaders
from src.models import load_checkpoint

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/alzheimer_mri")
    p.add_argument("--checkpoint", default="artifacts/best_model.pth")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, image_size = load_checkpoint(args.checkpoint, device)
    _, _, loader, _ = make_loaders(args.data_dir, image_size, args.batch_size)
    if loader is None:
        raise FileNotFoundError("No test/ folder found. Add a held-out test split.")
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(pred.tolist())
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    metrics = {"accuracy": accuracy_score(y_true, y_pred),
               "macro_f1": f1_score(y_true, y_pred, average="macro"),
               "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
               "classification_report": report}
    out = Path("artifacts"); out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(classification_report(
        y_true, y_pred, target_names=classes, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="True",
           title="Held-out test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=160)
    print(json.dumps({k:v for k,v in metrics.items() if k != "classification_report"}, indent=2))

if __name__ == "__main__":
    main()
