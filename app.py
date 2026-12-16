import csv
import io
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.cbam_inference import CLASS_NAMES, load_model
from src.clinical_dashboard_ui import render_dashboard
from src.report import build_pdf_report


st.set_page_config(page_title="NeuroFed-XAI | MRI Research", page_icon="🧠", layout="wide")

CHECKPOINT = Path("artifacts/best_model.pth")
IMAGE_SIZE = 224
PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def cached_model(checkpoint_path, device_name, modified):
    device = torch.device(device_name)
    return load_model(checkpoint_path, device), device


def make_gradcam(model, tensor, class_index):
    activations, gradients = {}, {}

    def capture(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = model.features[-1].register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        logits[:, class_index].sum().backward()
        weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        handle.remove()


def make_overlay(image, cam):
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    return Image.fromarray(np.clip(0.60 * base + 0.40 * heat, 0, 255).astype(np.uint8))


def analyze_files(model, device, uploads):
    results = []
    progress = st.progress(0, text="Preparing MRI images...")
    for index, uploaded in enumerate(uploads):
        try:
            image = Image.open(uploaded).convert("RGB")
            tensor = PREPROCESS(image).unsqueeze(0).to(device)
            model.eval()
            start = datetime.now()
            with torch.inference_mode():
                logits = model(tensor)
                scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
            elapsed = (datetime.now() - start).total_seconds() * 1000
            class_index = int(np.argmax(scores))
            results.append({
                "filename": uploaded.name,
                "image": image.copy(),
                "tensor": tensor.detach(),
                "scores": scores,
                "class_index": class_index,
                "inference_ms": elapsed,
                "width": image.width,
                "height": image.height,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
        except Exception as exc:
            st.error(f"Could not process {uploaded.name}: {exc}")
        progress.progress((index + 1) / len(uploads), text=f"Processed {index + 1} of {len(uploads)}")
    progress.empty()
    return results


# Compact styling inspired by modern clinical software, without implying clinical validation.
st.markdown("""
<style>
.stApp {background: linear-gradient(145deg, #07182d 0%, #0b2b50 58%, #102f5b 100%);}
[data-testid="stHeader"] {background: transparent;}
.hero {padding: 1.2rem 0 0.4rem 0;}
.hero h1 {font-size: clamp(2rem, 4vw, 3.3rem); line-height: 1.12; color: #f4f8ff; margin-bottom: .4rem;}
.hero p {color: #b8cce5; font-size: 1.05rem;}
.panel {background: rgba(17, 48, 83, .78); border: 1px solid rgba(91, 176, 230, .25); border-radius: 16px; padding: 1rem 1.2rem;}
.small-note {color: #b8cce5; font-size: .9rem;}
div[data-testid="stMetric"] {background: rgba(15, 48, 83, .72); border: 1px solid rgba(91,176,230,.25); padding: 12px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

# In-app navigation is reliable on Streamlit Cloud and avoids page-discovery issues.
if "show_clinical_dashboard" not in st.session_state:
    st.session_state.show_clinical_dashboard = False
with st.sidebar:
    st.markdown("## NeuroFed-XAI")
    st.caption("MRI image-classification research prototype")
    if st.button("Open Advanced Research Dashboard", use_container_width=True):
        st.session_state.show_clinical_dashboard = True
        st.rerun()
if st.session_state.show_clinical_dashboard:
    if st.button("← Back to Patient-Friendly View"):
        st.session_state.show_clinical_dashboard = False
        st.rerun()
    render_dashboard()
    st.stop()

st.markdown("""
<div class="hero">
  <h1>🧠 Understand your MRI model output</h1>
  <p>Upload one or more 2D MRI images to view the model's dataset category, score distribution, and Grad-CAM visualization.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Research and education only. This experimental model cannot diagnose Alzheimer’s disease, "
    "estimate an individual's clinical risk, or replace a radiologist or clinician. "
    "Do not use its output to make healthcare decisions."
)

with st.sidebar:
    st.markdown("### Model information")
    st.write("**Architecture:** EfficientNet-B0 + CBAM")
    st.write("**Input:** 224 × 224 RGB")
    st.write("**Output classes:** 4 dataset categories")
    st.write("**Checkpoint:** artifacts/best_model.pth")
    st.divider()
    st.caption("Softmax scores are model outputs, not calibrated probabilities of disease.")

if not CHECKPOINT.is_file():
    st.error("Model checkpoint not found. Place your trained best_model.pth at artifacts/best_model.pth. Model weights are excluded from Git.")
    st.stop()

device_name = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model, device = cached_model(str(CHECKPOINT), device_name, CHECKPOINT.stat().st_mtime_ns)
except Exception as exc:
    st.exception(exc)
    st.stop()

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.markdown("### 1. Add scan images")
    display_name = st.text_input("Name or session label (optional)", placeholder="e.g. Research session 01")
    uploads = st.file_uploader(
        "Select one or multiple 2D MRI images",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        help="You can select multiple files in the file picker using Ctrl or Shift. This prototype accepts 2D image files, not DICOM series.",
        key="patient_mri_uploads",
    )
    if uploads:
        st.caption(f"{len(uploads)} image(s) selected")
        st.write(", ".join(upload.name for upload in uploads[:5]) + (" ..." if len(uploads) > 5 else ""))
    analyze = st.button("Analyze selected image(s)", type="primary", use_container_width=True, disabled=not uploads)

with right:
    st.markdown("### What this prototype provides")
    st.markdown("""
    <div class="panel">
      <p>• Dataset-category prediction for each uploaded image</p>
      <p>• Scores for all four model output classes</p>
      <p>• Grad-CAM overlay showing image regions that influenced the selected class score</p>
      <p>• Downloadable CSV and PDF research summaries</p>
    </div>
    """, unsafe_allow_html=True)

if analyze:
    st.session_state["patient_results"] = analyze_files(model, device, uploads)
    st.session_state["patient_session_label"] = display_name.strip() or "Unlabelled session"
    history = st.session_state.setdefault("patient_history", [])
    for item in st.session_state["patient_results"]:
        history.append({
            "timestamp": item["timestamp"],
            "filename": item["filename"],
            "predicted_class": CLASS_NAMES[item["class_index"]],
            "top_score": float(item["scores"][item["class_index"]]),
            "inference_ms": float(item["inference_ms"]),
        })
    st.session_state["patient_history"] = history[-100:]

results = st.session_state.get("patient_results", [])
if results:
    st.divider()
    st.markdown("### 2. Analysis summary")
    summary_rows = [{
        "Image": item["filename"],
        "Predicted dataset class": CLASS_NAMES[item["class_index"]].replace("_", " "),
        "Top softmax score": float(item["scores"][item["class_index"]]),
        "Inference time (ms)": item["inference_ms"],
        "Image dimensions": f'{item["width"]} × {item["height"]}',
    } for item in results]
    summary = pd.DataFrame(summary_rows)
    m1, m2, m3 = st.columns(3)
    m1.metric("Images processed", len(results))
    m2.metric("Mean inference time", f'{summary["Inference time (ms)"].mean():.1f} ms')
    m3.metric("Model runtime", device_name.upper())
    st.dataframe(
        summary.style.format({"Top softmax score": "{:.2%}", "Inference time (ms)": "{:.1f}"}),
        hide_index=True, use_container_width=True
    )
    history = st.session_state.get("patient_history", [])
    with st.expander("View current-session prediction history"):
        if history:
            history_frame = pd.DataFrame(history).sort_values("timestamp", ascending=False)
            st.dataframe(history_frame, hide_index=True, use_container_width=True)
            st.download_button("Export session history (CSV)", history_frame.to_csv(index=False), "neurofed_patient_history.csv", "text/csv")
        else:
            st.caption("History appears here after analyses and is cleared when the browser session ends.")

    compare_names = st.multiselect(
        "Compare images from this batch (up to 4)",
        [item["filename"] for item in results],
        default=[item["filename"] for item in results[:min(2, len(results))]],
    )
    if len(compare_names) > 4:
        st.warning("Select no more than four images; showing the first four selected.")
        compare_names = compare_names[:4]
    if compare_names:
        compare_cols = st.columns(len(compare_names))
        for col, name in zip(compare_cols, compare_names):
            item = next(x for x in results if x["filename"] == name)
            with col:
                st.image(item["image"], caption=name, use_container_width=True)
                st.write(f"**{CLASS_NAMES[item['class_index']].replace('_', ' ')}**")
                st.metric("Top softmax score", f"{item['scores'][item['class_index']]:.1%}")

    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["Image", "Dataset class", "Softmax score"])
    for item in results:
        for class_name, score in zip(CLASS_NAMES, item["scores"]):
            writer.writerow([item["filename"], class_name, f"{float(score):.8f}"])
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download all scores (CSV)", csv_buffer.getvalue(),
        file_name="neurofed_batch_scores.csv", mime="text/csv", use_container_width=True
    )
    d2.download_button(
        "Download summary table (CSV)", summary.to_csv(index=False),
        file_name="neurofed_batch_summary.csv", mime="text/csv", use_container_width=True
    )

    st.markdown("### 3. Review an image")
    selected_name = st.selectbox("Choose an uploaded image", [item["filename"] for item in results])
    selected = next(item for item in results if item["filename"] == selected_name)
    predicted = CLASS_NAMES[selected["class_index"]]
    explain_class = st.selectbox(
        "Grad-CAM target class",
        options=list(range(len(CLASS_NAMES))),
        format_func=lambda idx: CLASS_NAMES[idx].replace("_", " "),
        index=selected["class_index"],
        help="Select the class score to explain. This does not change the model prediction."
    )
    overlay_alpha = st.slider("Grad-CAM overlay strength", 0.10, 0.80, 0.40, 0.02)
    st.markdown(f"#### Model output: {predicted.replace('_', ' ')}")
    st.caption("This is a dataset label selected by the model, not a medical diagnosis.")
    score_frame = pd.DataFrame({
        "Dataset class": [name.replace("_", " ") for name in CLASS_NAMES],
        "Softmax score": selected["scores"],
    }).sort_values("Softmax score", ascending=False)
    score_col, chart_col = st.columns([1, 1])
    with score_col:
        st.dataframe(score_frame.style.format({"Softmax score": "{:.2%}"}), hide_index=True, use_container_width=True)
    with chart_col:
        st.bar_chart(score_frame.set_index("Dataset class"))

    with st.spinner("Generating Grad-CAM visualization..."):
        cam = make_gradcam(model, selected["tensor"], explain_class)
        heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
        base = np.asarray(selected["image"].resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
        overlay = Image.fromarray(np.clip((1 - overlay_alpha) * base + overlay_alpha * heat, 0, 255).astype(np.uint8))
    image_col, heat_col = st.columns(2)
    image_col.image(selected["image"], caption="Uploaded MRI image", use_container_width=True)
    heat_col.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
    st.caption(
        "Grad-CAM highlights image regions that influenced this model's selected class score. "
        "It does not identify anatomical disease regions or prove clinical reasoning."
    )

    pdf = build_pdf_report(
        selected["filename"], predicted, selected["scores"],
        "Patient-friendly multi-image interface", datetime.now()
    )
    st.download_button(
        "Download selected-image PDF report", pdf,
        file_name="neurofed_mri_research_summary.pdf", mime="application/pdf"
    )

    st.markdown("### Suggested next steps")
    st.info(
        "If this is a real medical scan, use the original radiology report and discuss it with "
        "a qualified neurologist or radiologist. This prototype's output should not guide care."
    )
    if st.button("Clear current session results"):
        st.session_state.pop("patient_results", None)
        st.session_state.pop("patient_session_label", None)
        st.rerun()
else:
    st.info("Select one or more MRI image files above, then choose **Analyze selected image(s)**.")
