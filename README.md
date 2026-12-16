# NeuroFed-XAI 🧠

**NeuroFed-XAI is an explainable deep-learning research prototype for 2D brain MRI image classification. It combines EfficientNet-B0, CBAM attention, Grad-CAM visualizations, PDF/CSV research exports, and two in-app experiences: a patient-friendly view and an advanced research dashboard.**

<p align="center">
  <a href="https://neurofedai.streamlit.app/"><strong>🚀 Launch the live Streamlit app</strong></a>
  ·
  <a href="https://github.com/Snehal1808/NeuroFed-AI"><strong>Source code</strong></a>
</p>

> **Important:** NeuroFed-XAI is an experimental research and educational project, not a medical device. It does not diagnose Alzheimer's disease, estimate an individual's clinical risk, or support screening, triage, or treatment decisions. Never use its outputs to make healthcare decisions.

## Overview

NeuroFed-XAI explores explainable deep learning for classifying 2D brain MRI images into the four dataset categories used during training. It combines an EfficientNet-B0 image backbone with a Convolutional Block Attention Module (CBAM), and provides Grad-CAM visualizations to inspect which image regions influenced a model output.

The project includes two views inside a single Streamlit application, with one clear navigation flow:

- **Patient-friendly view:** a simpler workflow for uploading multiple MRI images, reviewing model outputs, and downloading research summaries.
- **Advanced research dashboard:** a dark, analyst-oriented workspace for batch inference, prediction distribution, Grad-CAM review, runtime information, and optional evaluation/federated-learning artifacts.

The sidebar contains only one dashboard navigation button: **Open Advanced Research Dashboard**. Once inside the dashboard, use **Back to Patient-Friendly View** to return. The dashboard is rendered inside the main app rather than exposed as a second Streamlit multipage entry, avoiding duplicate dashboard navigation buttons.

The term *clinical dashboard* describes the interface style only. It is not a validated clinical decision-support system.

## About

NeuroFed-XAI is an academic project exploring attention-based deep learning and explainable AI for brain MRI image classification. It is designed to demonstrate an end-to-end research workflow—from image upload and model inference to Grad-CAM inspection and exportable experiment summaries—through a patient-friendly interface and an advanced research workspace. It is not intended for diagnosis, screening, prognosis, or treatment guidance.

## Live application

**[Open NeuroFed-XAI on Streamlit](https://neurofedai.streamlit.app/)**

The app requires a compatible trained checkpoint to be present in its deployment environment. If the checkpoint is not bundled or configured for the deployment, inference will not be available.

## Features

### Patient-friendly interface
- Upload one or multiple 2D MRI image files.
- Process each image independently and display its predicted dataset category.
- Review softmax scores across all four output classes.
- Compare up to four images from the current batch side by side.
- Review a current-session prediction history, filter it, and export it as CSV.
- Choose the Grad-CAM target class and adjust overlay strength.
- Download batch score and summary CSV files.
- Download a PDF research summary for the selected image.
- Clear the current session's analysis results.
- Session history is temporary and is not stored in a database; it resets when the Streamlit session ends.

### Advanced clinical research dashboard
- Dark, three-panel research workstation inspired by clinical imaging software: input/model controls on the left, scan review in the center, and model analysis on the right.
- Batch MRI inference with per-image processing time and image dimensions.
- Original MRI and its computed Grad-CAM overlay side by side; select the target class and adjust overlay strength.
- Class-score distribution and prediction summary for the selected image.
- Compare up to four images and inspect their class-score distributions.
- Current-session prediction history and CSV export.
- PDF export for a selected image.
- Runtime, checkpoint size, and device metadata.
- Optional held-out evaluation artifacts, including accuracy, macro/weighted F1, per-class metrics, and a confusion matrix when the corresponding files are supplied.
- Federated-learning experiment monitor that reads supplied CSV/JSON artifacts and plots metrics by aggregation round; it displays an explicit empty state when no experiment artifacts are available.
- No synthetic 3D brain, fabricated anatomical activation percentages, or unsupported clinical interpretation.

### Explainability
Grad-CAM is calculated from the final EfficientNet feature block. It highlights image regions that influence the selected class score. It does **not** identify disease-specific anatomical regions, establish a biomarker, or prove that the model is reasoning correctly.

## Model and preprocessing

| Component | Implementation |
|---|---|
| Image backbone | EfficientNet-B0 |
| Attention | CBAM (channel and spatial attention) |
| Output head | Fully connected layer, 4 classes |
| Input | 224 × 224 RGB |
| Normalization | ImageNet mean and standard deviation |
| Explanation | Grad-CAM |
| Inference framework | PyTorch / TorchVision |
| Interface | Streamlit |
| Reports | ReportLab PDF |

### Output categories

The checkpoint expects the following class order:

1. `Mild_Demented`
2. `Moderate_Demented`
3. `Non_Demented`
4. `Very_Mild_Demented`

These are dataset folder labels, not clinical diagnoses. Softmax outputs are uncalibrated model scores; they should not be interpreted as a person's probability of having Alzheimer's disease.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Snehal1808/NeuroFed-AI.git
cd NeuroFed-AI
```

### 2. Create an environment and install dependencies

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

### 3. Add the trained checkpoint

Place the compatible PyTorch state-dictionary checkpoint at:

```
artifacts/best_model.pth
```

The checkpoint is intentionally excluded from Git because model weights can be large. The application cannot run inference until this file is available locally or configured as a deployment asset. The checkpoint must match the architecture and class order documented above.

### 4. Launch the application

```bash
streamlit run app.py
```

Use the single sidebar button **Open Advanced Research Dashboard** to enter the advanced workspace. Inside it, select **Back to Patient-Friendly View** to return. There is no separate Clinical Research Dashboard item in Streamlit's automatic page navigation.

## Optional evaluation artifacts

The advanced dashboard can display held-out evaluation results when these files are available:

- `artifacts/metrics.json`
- `artifacts/confusion_matrix.png` (optional)

Generate evaluation artifacts using the repository's evaluation script and a held-out test dataset:

```bash
python -m src.evaluate --data-dir data/alzheimer_mri --checkpoint artifacts/best_model.pth
```

Check the script's available arguments and dataset layout before running it. Metrics should only be reported with the test split methodology and class-wise results; accuracy alone can conceal poor performance on minority classes.

## Repository layout

```
NeuroFed-AI/
├── app.py                         # Patient-friendly Streamlit app + navigation
├── clinical_dashboard.py          # Optional standalone research dashboard entry point
├── src/
│   ├── cbam_inference.py           # EfficientNet-B0 + CBAM model and loader
│   ├── clinical_dashboard_ui.py    # Advanced dashboard interface
│   ├── explain.py                   # Explainability utilities
│   ├── report.py                    # PDF research report generation
│   ├── models.py                    # Model definitions
│   ├── train.py                     # Training pipeline
│   └── evaluate.py                  # Evaluation utilities
├── federated/                      # Educational Flower federated-learning scaffold
├── artifacts/                      # Local checkpoint and optional evaluation outputs
├── requirements.txt
└── README.md
```

Some paths may contain additional utilities; this overview lists the main application and model components.

## Research limitations

- **Dataset labels:** The four output categories are inherited from the dataset's folder structure and are not independently verified clinical diagnoses.
- **Patient-level leakage:** Image-level splitting can place images from the same person in different splits. Patient-level independent splitting is needed to reduce this risk.
- **Class imbalance:** Minority categories can be underrepresented and may have substantially weaker performance than overall accuracy suggests.
- **External validation:** Results on one dataset do not establish generalization to other scanners, hospitals, populations, or acquisition protocols.
- **Explainability limits:** Grad-CAM is an attribution visualization, not proof of causal or clinically meaningful reasoning.
- **Confidence limits:** Softmax scores are not calibrated clinical probabilities.
- **Federated learning scope:** The `federated/` directory is an educational Flower simulation scaffold. It does not demonstrate a deployed multi-hospital federation, secure aggregation, differential privacy, or regulatory compliance.
- **Input scope:** The current interfaces accept 2D PNG, JPG/JPEG, BMP, and TIFF images. They do not provide a DICOM-series or full 3D MRI workflow.

## Responsible use

Use only de-identified images that you are authorized to process. Avoid uploading identifiable patient information to a public demo. For real medical concerns, consult a qualified radiologist or neurologist and rely on the official clinical assessment—not this prototype.

## Acknowledgements

Built as an educational exploration of deep learning, attention mechanisms, explainable AI, and federated-learning concepts for medical imaging.

---

**Project:** NeuroFed-XAI  
**Live demo:** https://neurofedai.streamlit.app/  
**Repository:** https://github.com/Snehal1808/NeuroFed-AI
