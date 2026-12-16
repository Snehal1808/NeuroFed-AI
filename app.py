import io
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib
from src.report import build_pdf_report

from src.cbam_inference import CLASS_NAMES, load_model
from src.clinical_dashboard_ui import render_dashboard

st.set_page_config(page_title="NeuroFed-XAI | Patient", page_icon="🧠", layout="wide")
st.title("🧠 Brain MRI – AI Research Summary")
st.caption("Patient-friendly view of an experimental image-classification model. This is not a diagnosis.")

# In-app navigation avoids relying on Streamlit's page discovery in cloud deployments.
if "show_clinical_dashboard" not in st.session_state:
    st.session_state.show_clinical_dashboard = False
with st.sidebar:
    if st.button("Open Clinical Research Dashboard", use_container_width=True):
        st.session_state.show_clinical_dashboard = True
        st.rerun()
if st.session_state.show_clinical_dashboard:
    if st.button("← Back to Patient View"):
        st.session_state.show_clinical_dashboard = False
        st.rerun()
    render_dashboard()
    st.stop()


CHECKPOINT = Path("artifacts/best_model.pth")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

@st.cache_resource
def cached_model(checkpoint_path, device_name, modified):
    device = torch.device(device_name)
    model = load_model(checkpoint_path, device)
    return model, device

def gradcam(model, x, class_index):
    activations, gradients = {}, {}
    target_layer = model.features[-1]

    def forward_hook(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[:, class_index].sum().backward()
        weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        handle.remove()

def make_overlay(image, cam, alpha=0.40):
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(image.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32)
    blended = (1 - alpha) * base + alpha * heat.astype(np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

with st.sidebar:
    st.header("Model details")
    st.write("**Architecture:** EfficientNet-B0 + CBAM")
    st.write("**Input:** 224 × 224 RGB")
    st.write("**Classes:** 4")
    st.write("**Checkpoint:** artifacts/best_model.pth")
    st.divider()
    st.warning("Research and education only. This tool cannot diagnose Alzheimer’s disease or replace a radiologist or clinician. Please discuss MRI findings with a qualified healthcare professional.")

if not CHECKPOINT.is_file():
    st.error("Checkpoint missing. Copy your trained best_model.pth to artifacts/best_model.pth. The model weights are excluded from Git.")
    st.stop()

device_name = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model, device = cached_model(str(CHECKPOINT), device_name, CHECKPOINT.stat().st_mtime_ns)
except Exception as exc:
    st.exception(exc)
    st.stop()

uploader_col, info_col = st.columns([1.1, 0.9], gap="large")
with uploader_col:
    st.subheader("Upload an MRI image")
    uploaded = st.file_uploader("Select a 2D MRI image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Image could not be opened: {exc}")
        st.stop()

    x = PREPROCESS(image).unsqueeze(0).to(device)
    with st.spinner("Generating prediction and Grad-CAM..."):
        model.eval()
        with torch.no_grad():
            logits = model(x)
            scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
        predicted_index = int(scores.argmax())
        cam = gradcam(model, x, predicted_index)
        overlay = make_overlay(image, cam)

    with uploader_col:
        st.image(image, caption="Uploaded MRI", use_container_width=True)

    with info_col:
        st.subheader("Prediction")
        st.metric("Predicted dataset class", CLASS_NAMES[predicted_index].replace("_", " "))
        st.metric("Highest softmax score", f"{scores[predicted_index] * 100:.2f}%")
        st.caption("Softmax score is not a calibrated probability of disease.")
        score_df = pd.DataFrame({
            "Class": [name.replace("_", " ") for name in CLASS_NAMES],
            "Score": scores,
        }).sort_values("Score", ascending=False)
        st.dataframe(score_df.style.format({"Score": "{:.2%}"}), hide_index=True, use_container_width=True)
        st.bar_chart(score_df.set_index("Class"))

    st.subheader("Grad-CAM explanation")
    g1, g2 = st.columns(2)
    with g1:
        st.image(image.resize((IMG_SIZE, IMG_SIZE)), caption="Model input (224 × 224)", use_container_width=True)
    with g2:
        st.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
    st.caption("Grad-CAM highlights regions contributing to this model's selected class score. It is not clinical evidence.")

    if "history" not in st.session_state:
        st.session_state.history = []
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": uploaded.name,
        "prediction": CLASS_NAMES[predicted_index],
        "top_softmax_score": float(scores[predicted_index]),
    }
    st.session_state.history.append(record)

    report = io.StringIO()
    writer = csv.writer(report)
    writer.writerow(["Class", "Softmax score"])
    for name, score in zip(CLASS_NAMES, scores):
        writer.writerow([name, f"{score:.8f}"])
    st.download_button("Download prediction CSV", report.getvalue(), "neurofed_prediction.csv", "text/csv")
    st.download_button("Download PDF summary", build_pdf_report(uploaded.name, CLASS_NAMES[predicted_index], scores, "Patient-friendly interface", datetime.now()), "neurofed_patient_summary.pdf", "application/pdf")

if st.session_state.get("history"):
    st.divider()
    st.subheader("Session prediction history")
    history = pd.DataFrame(st.session_state.history)
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button("Download session history", history.to_csv(index=False), "neurofed_history.csv", "text/csv")
else:
    st.info("Upload an image to generate a prediction and explanation.")

