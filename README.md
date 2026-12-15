# NeuroFed-XAI

**Privacy-Preserving Explainable Alzheimer's MRI Classification — research prototype**

Experimental four-class MRI image classifier using EfficientNet-B0 + CBAM, Grad-CAM visualization, two separate Streamlit interfaces and downloadable PDF reports.

> **Research/education use only. Not a medical device.** Outputs must not be used for diagnosis, screening, triage, or treatment decisions.

## Two web interfaces

### 1. Patient-friendly interface (default)
Run:
```bash
streamlit run app.py
```
Provides simple-language context, MRI upload, predicted dataset category, all-class model scores, Grad-CAM overlay and a downloadable PDF summary.

### 2. Dark clinical research dashboard
Run in another terminal:
```bash
streamlit run clinical_dashboard.py --server.port 8502
```
Provides a dark research dashboard with runtime/model metadata, prediction metrics, class-score chart/table, Grad-CAM overlay and downloadable PDF research report. This is not a clinical decision-support system.

## Interactive 3D brain view

Both interfaces include an interactive Three.js brain illustration. Drag to rotate, scroll to zoom, and right-drag to pan. The model is an anatomical-style educational illustration generated in the browser; it is **not** a reconstruction of the uploaded MRI, a patient-specific segmentation, or a diagnostic visualization. Three.js and OrbitControls are loaded from jsDelivr, so the visualization requires an internet connection in the browser.

## PDF reports
Both interfaces generate a PDF per inference. The report includes the source filename, interface, timestamp, predicted dataset category, all four softmax scores and limitations. It does not embed the MRI image or Grad-CAM map.

## Checkpoint setup
Both apps expect the plain PyTorch state dictionary at `artifacts/best_model.pth`. The binary checkpoint is excluded by `.gitignore`; copy your trained checkpoint into that path locally.

## Install and run
Python 3.10 or 3.11 recommended.
```bash
pip install -r requirements.txt
streamlit run app.py
```
Use the second command above to start the clinical research dashboard. Both apps use CUDA when available and otherwise run on CPU.

## Model details
EfficientNet-B0 + CBAM, 224 × 224 RGB input, ImageNet normalization. Checkpoint class order:
1. `Mild_Demented`
2. `Moderate_Demented`
3. `Non_Demented`
4. `Very_Mild_Demented`

Softmax scores are not calibrated clinical probabilities.

## Training and federated scaffold
Training pipeline, dataset loader and evaluation utility are under `src/`. The `federated/` directory contains an educational Flower simulation scaffold. A local simulation does not establish real multi-hospital collaboration, secure aggregation, differential privacy, or regulatory compliance.

## Limitations
- Dataset folder labels are reproduced as supplied and are not validated clinical ground truth.
- Image-level splits can leak subject-specific information when a patient contributes multiple images.
- Grad-CAM illustrates model sensitivity; it does not prove clinically meaningful reasoning.
- Patient-level independent splits and external validation are needed before generalization claims.
- The apps and PDF are not substitutes for radiology reports or clinician interpretation.
