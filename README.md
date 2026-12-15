# NeuroFed-XAI

**Privacy-Preserving Explainable Alzheimer's MRI Classification — research prototype**

This repository includes an experimental four-class Alzheimer MRI classifier using EfficientNet-B0 + CBAM, Grad-CAM visualization, two Streamlit presentation modes, downloadable PDF reports, training/evaluation utilities and an optional Flower federated-learning scaffold.

> **Research/education use only.** This is not a medical device. Model outputs and Grad-CAM maps must not be used for diagnosis, screening, or treatment decisions.

## Two inference interfaces

Run the app with `streamlit run app.py` and choose a workspace in the sidebar:

- **Patient-friendly:** plain-language explanation of the model's dataset label, a simple result summary, Grad-CAM visualization and expandable class scores.
- **Clinical dashboard:** dark technical workspace with the uploaded image, Grad-CAM overlay, all four class scores, a score chart and session history.

Both interfaces use the same underlying model and inference pipeline. They differ in presentation, not model accuracy or clinical validity.

## Downloadable reports

After an image is analyzed, select **Download PDF report**. The report contains:
- Uploaded image filename and report-generation timestamp
- Predicted dataset class
- Softmax scores for all four classes
- Uploaded MRI image and Grad-CAM overlay
- Research-use and clinical-safety limitations

CSV downloads are also available for class scores and session history. Softmax values are model scores, not calibrated disease probabilities.

## Checkpoint setup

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

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs on CPU and automatically uses CUDA when available. ReportLab is included in `requirements.txt` to generate PDF reports.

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

## Limitations

- Dataset folder labels are reproduced as supplied and are not validated clinical ground truth.
- Image-level splits can leak subject-specific information when a patient contributes multiple images.
- Grad-CAM illustrates model sensitivity; it does not prove clinically meaningful reasoning.
- Softmax scores are not calibrated clinical confidence.
- External and patient-level validation is needed before making generalization claims.
- The PDF is an informational model-output report, not a clinical report or diagnosis.
