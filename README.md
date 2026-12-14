# NeuroFed-XAI

**Privacy-Preserving Explainable Alzheimer's MRI Classification — research prototype**

This repository includes an experimental four-class Alzheimer MRI classifier using EfficientNet-B0 + CBAM, Grad-CAM visualization, a Streamlit inference dashboard, training/evaluation utilities and an optional Flower federated-learning scaffold.

> **Research/education use only.** This is not a medical device. Model outputs and Grad-CAM maps must not be used for diagnosis, screening, or treatment decisions.

## Inference dashboard

The Streamlit application uses the trained **EfficientNet-B0 + CBAM** checkpoint and provides:
- MRI image upload and four-class prediction
- Softmax score display for all four dataset classes
- Grad-CAM overlay
- Session prediction history and CSV export

### Checkpoint setup

The app expects the plain PyTorch state dictionary at:

```text
artifacts/best_model.pth
```

The binary checkpoint is not tracked by this repository's `.gitignore`. Copy your trained `best_model.pth` into `artifacts/` locally. To commit it using Git, force-add it because the checkpoint pattern is ignored:

```bash
git add -f artifacts/best_model.pth
git commit -m "Add trained EfficientNet-B0 CBAM checkpoint"
git push
```

Or use GitHub's **Add file → Upload files** and upload `best_model.pth` into the `artifacts/` folder.

### Run locally

Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs on CPU and automatically uses CUDA when available.

## Model details

Architecture: EfficientNet-B0 + CBAM, 224 × 224 RGB input, ImageNet normalization.

Checkpoint class order:
1. `Mild_Demented`
2. `Moderate_Demented`
3. `Non_Demented`
4. `Very_Mild_Demented`

Displayed softmax values are model scores, not clinically calibrated probabilities.

## Training and evaluation

The training pipeline, dataset loader and evaluation utility are available under `src/`. The KaggleHub Colab training notebook is a separate companion deliverable and can be placed in `notebooks/` when you add it to the repository. It downloads `uraninjo/augmented-alzheimer-mri-dataset` directly with `kagglehub`.

Review data-splitting assumptions before reporting results. Patient-level independent splits and external validation are preferable; image-level random splits can overstate generalization.

## Federated-learning scaffold

The `federated/` directory contains an educational Flower simulation scaffold. A local simulation does not establish real multi-hospital collaboration, secure aggregation, differential privacy, or regulatory compliance.

## Repository structure

```text
NeuroFed-AI/
├── app.py
├── requirements.txt
├── requirements-federated.txt
├── config.yaml
├── README.md
├── artifacts/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── models.py
│   ├── cbam_inference.py
│   ├── explain.py
│   ├── data.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── 00_quickstart.md
└── federated/
    ├── README.md
    ├── model.py
    └── run_federated.py
```

## Limitations

- Dataset folder labels are reproduced as supplied and are not validated clinical ground truth.
- Image-level splits can leak subject-specific information when a patient contributes multiple images.
- Grad-CAM illustrates model sensitivity; it does not prove clinically meaningful reasoning.
- Softmax scores are not calibrated clinical confidence.
- External and patient-level validation is needed before making generalization claims.
