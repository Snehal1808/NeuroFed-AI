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

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.utils import ImageReader

from src.cbam_inference import CLASS_NAMES, load_model

st.set_page_config(page_title="NeuroFed-XAI", page_icon="🧠", layout="wide")

CHECKPOINT = Path("artifacts/best_model.pth")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

PATIENT_EXPLANATIONS = {
    "Mild_Demented": "The model matched this image most closely with the dataset label ‘Mild Demented’. This is only an image-classification result, not a diagnosis.",
    "Moderate_Demented": "The model matched this image most closely with the dataset label ‘Moderate Demented’. This is only an image-classification result, not a diagnosis.",
    "Non_Demented": "The model matched this image most closely with the dataset label ‘Non Demented’. This does not rule out Alzheimer's disease or any other condition.",
    "Very_Mild_Demented": "The model matched this image most closely with the dataset label ‘Very Mild Demented’. This is only an image-classification result, not a diagnosis.",
}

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
        with torch.enable_grad():
            logits = model(x.requires_grad_(True))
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

def build_pdf_report(image, overlay, filename, prediction, scores, timestamp):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8,
                              leading=11, textColor=colors.HexColor("#555555")))
    story = [
        Paragraph("NeuroFed-XAI | MRI Image Analysis Report", styles["Title"]),
        Paragraph("AI research prototype — not a medical diagnostic report", styles["Heading2"]),
        Spacer(1, 5*mm),
        Paragraph(f"<b>Generated:</b> {timestamp}", styles["BodyText"]),
        Paragraph(f"<b>Image file:</b> {filename}", styles["BodyText"]),
        Paragraph(f"<b>Model output label:</b> {prediction.replace('_', ' ')}", styles["BodyText"]),
        Spacer(1, 4*mm),
    ]
    score_rows = [["Dataset class", "Softmax score"]]
    score_rows += [[name.replace("_", " "), f"{float(score)*100:.2f}%"]
                   for name, score in zip(CLASS_NAMES, scores)]
    table = Table(score_rows, colWidths=[95*mm, 45*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#CBD2D9")),
        ("PADDING", (0,0), (-1,-1), 7),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F0F4F8")]),
    ]))
    story += [table, Spacer(1, 5*mm), Paragraph("Input MRI and Grad-CAM overlay", styles["Heading2"])]
    for label, pil_image in [("Uploaded image", image), ("Grad-CAM overlay", overlay)]:
        img_buffer = io.BytesIO()
        pil_image.convert("RGB").save(img_buffer, format="PNG")
        img_buffer.seek(0)
        story.append(Paragraph(label, styles["BodyText"]))
        story.append(RLImage(img_buffer, width=68*mm, height=68*mm))
        story.append(Spacer(1, 3*mm))
    story += [
        Spacer(1, 3*mm),
        Paragraph("<b>Important limitations:</b> Softmax scores are model scores, not calibrated disease probabilities. "
                  "Grad-CAM is a visualization of model attention, not clinical evidence. This tool has not been "
                  "established as safe or effective for diagnosis, screening, treatment, or clinical decision-making. "
                  "Do not use this report to make medical decisions. Consult a qualified healthcare professional.",
                  styles["SmallNote"]),
    ]
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

st.title("🧠 NeuroFed-XAI")
st.caption("Explainable Alzheimer's MRI image-classification research prototype.")

with st.sidebar:
    st.header("Choose interface")
    interface = st.radio("Workspace", ["Patient-friendly", "Clinical dashboard"])
    st.divider()
    st.write("**Architecture:** EfficientNet-B0 + CBAM")
    st.write("**Input:** 224 × 224 RGB")
    st.write("**Dataset classes:** 4")
    st.write("**Inference device:** " + ("CUDA GPU" if torch.cuda.is_available() else "CPU"))
    st.warning("Research use only. Not a diagnostic tool. Never use predictions for clinical decisions.")

if interface == "Patient-friendly":
    st.markdown("## Understand your MRI image")
    st.write("Upload a supported 2D MRI image to see which of the model's four training labels it most resembles.")
    st.info("This tool cannot diagnose Alzheimer's disease, assess an individual's health, or replace a radiologist or neurologist.")
else:
    st.markdown("## Clinical analysis workspace")
    st.caption("Technical model output for research review. Scores are uncalibrated and must not be interpreted as clinical probabilities.")
    st.markdown("""
    <style>
    .stApp { background: #0b1220; color: #e5edf7; }
    [data-testid="stSidebar"] { background: #111c2e; }
    [data-testid="stMetric"] { background: #142238; border: 1px solid #2b405c; padding: 14px; border-radius: 10px; }
    [data-testid="stDataFrame"] { background: #142238; }
    </style>
    """, unsafe_allow_html=True)

if not CHECKPOINT.is_file():
    st.error("Checkpoint missing. Place your trained best_model.pth at artifacts/best_model.pth. Model weights are excluded from Git.")
    st.stop()

device_name = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model, device = cached_model(str(CHECKPOINT), device_name, CHECKPOINT.stat().st_mtime_ns)
except Exception as exc:
    st.exception(exc)
    st.stop()

uploaded = st.file_uploader("Upload a 2D MRI image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Image could not be opened: {exc}")
        st.stop()

    x = PREPROCESS(image).unsqueeze(0).to(device)
    with st.spinner("Running model inference and generating Grad-CAM..."):
        model.eval()
        with torch.no_grad():
            logits = model(x)
            scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
        predicted_index = int(scores.argmax())
        prediction = CLASS_NAMES[predicted_index]
        cam = gradcam(model, x, predicted_index)
        overlay = make_overlay(image, cam)
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    if interface == "Patient-friendly":
        st.success("Image analysis completed")
        st.subheader("What the AI model returned")
        st.markdown(f"### {prediction.replace('_', ' ')}")
        st.write(PATIENT_EXPLANATIONS[prediction])
        st.caption(f"Highest model score: {scores[predicted_index]*100:.1f}% — this is not the probability that a person has the condition.")
        st.subheader("How the model looked at the image")
        st.image(overlay, caption="Grad-CAM visualization. Highlighted regions show areas influencing the model; they do not identify disease.", use_container_width=True)
        with st.expander("See all model scores"):
            st.dataframe(pd.DataFrame({"Dataset class": [n.replace("_", " ") for n in CLASS_NAMES],
                                       "Softmax score": [f"{s*100:.2f}%" for s in scores]}),
                         hide_index=True, use_container_width=True)
    else:
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.image(image, caption="Uploaded MRI", use_container_width=True)
            st.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
        with right:
            st.metric("Predicted dataset class", prediction.replace("_", " "))
            st.metric("Highest softmax score", f"{scores[predicted_index]*100:.2f}%")
            score_df = pd.DataFrame({"Class": [n.replace("_", " ") for n in CLASS_NAMES], "Score": scores})
            st.dataframe(score_df.style.format({"Score": "{:.2%}"}), hide_index=True, use_container_width=True)
            st.bar_chart(score_df.set_index("Class"))
        st.caption("Grad-CAM highlights regions contributing to the selected class score. It is not clinical evidence.")

    st.divider()
    st.subheader("Export analysis")
    pdf_bytes = build_pdf_report(image, overlay, uploaded.name, prediction, scores, timestamp)
    st.download_button("📄 Download PDF report", data=pdf_bytes,
                       file_name=f"neurofed_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                       mime="application/pdf", type="primary")
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["Dataset class", "Softmax score"])
    for name, score in zip(CLASS_NAMES, scores):
        writer.writerow([name, f"{float(score):.8f}"])
    st.download_button("Download scores as CSV", csv_buffer.getvalue(),
                       "neurofed_prediction.csv", "text/csv")

    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append({
        "timestamp": timestamp, "filename": uploaded.name,
        "interface": interface, "prediction": prediction,
        "top_softmax_score": float(scores[predicted_index]),
    })

if st.session_state.get("history"):
    st.divider()
    st.subheader("Session analysis history")
    history = pd.DataFrame(st.session_state.history)
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button("Download session history (CSV)", history.to_csv(index=False),
                       "neurofed_history.csv", "text/csv")
else:
    st.info("Upload an image to begin. The selected workspace changes how results are presented.")
