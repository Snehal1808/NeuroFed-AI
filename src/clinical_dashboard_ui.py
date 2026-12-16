from datetime import datetime
from pathlib import Path
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.cbam_inference import CLASS_NAMES, load_model
from src.report import build_pdf_report


CHECKPOINT = Path("artifacts/best_model.pth")
IMAGE_SIZE = 224
PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


@st.cache_resource
def get_model(path, mtime_ns, device_name):
    device = torch.device(device_name)
    return load_model(path, device), device


def make_gradcam(model, x, class_index):
    activations, gradients = {}, {}

    def capture(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    handle = model.features[-1].register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[:, class_index].sum().backward()
        weights = gradients["value"].mean((2, 3), keepdim=True)
        cam = F.relu((weights * activations["value"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        handle.remove()


def make_overlay(image, cam):
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    return Image.fromarray(np.clip(.58 * base + .42 * heat, 0, 255).astype(np.uint8))


def show_evaluation_artifacts():
    st.subheader("Held-out evaluation")
    metrics_path = Path("artifacts/metrics.json")
    matrix_path = Path("artifacts/confusion_matrix.png")
    if not metrics_path.exists():
        st.info(
            "No evaluation metrics are bundled with this deployment. Generate them from a "
            "held-out test set with: "
            "`python -m src.evaluate --data-dir data/alzheimer_mri --checkpoint artifacts/best_model.pth`. "
            "Then make the resulting artifacts available to the deployment."
        )
        return

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        m1, m2, m3 = st.columns(3)
        m1.metric("Test accuracy", f"{metrics.get('accuracy', 0):.1%}")
        m2.metric("Macro F1", f"{metrics.get('macro_f1', 0):.3f}")
        m3.metric("Weighted F1", f"{metrics.get('weighted_f1', 0):.3f}")

        report = metrics.get("classification_report", {})
        rows = []
        for class_name in CLASS_NAMES:
            values = report.get(class_name, {})
            if values:
                rows.append({
                    "Class": class_name.replace("_", " "),
                    "Precision": values.get("precision", 0),
                    "Recall": values.get("recall", 0),
                    "F1-score": values.get("f1-score", 0),
                    "Support": int(values.get("support", 0)),
                })
        if rows:
            st.markdown("**Per-class performance**")
            st.dataframe(
                pd.DataFrame(rows).style.format({
                    "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"
                }),
                hide_index=True, use_container_width=True
            )
        if matrix_path.exists():
            st.image(str(matrix_path), caption="Held-out test confusion matrix", use_container_width=True)
        st.caption("These metrics are only as reliable as the test split and its labels.")
    except Exception as exc:
        st.error(f"Could not read evaluation artifacts: {exc}")


def render_dashboard():
    st.markdown("""
    <style>
    .stApp {background:#0b1220;color:#e5edf7}
    [data-testid="stSidebar"] {background:#111c2e}
    [data-testid="stMetric"] {background:#16243a;padding:14px;border:1px solid #263b59;border-radius:12px}
    h1,h2,h3,p,label {color:#e5edf7}
    </style>
    """, unsafe_allow_html=True)
    st.title("NEUROFED-XAI")
    st.caption("ADVANCED RESEARCH DASHBOARD · EfficientNet-B0 + CBAM · Grad-CAM")
    st.warning(
        "Research prototype only — not a medical device. Do not use for diagnosis, screening, "
        "triage, treatment, or individual clinical decisions."
    )

    if not CHECKPOINT.exists():
        st.error("Checkpoint missing: artifacts/best_model.pth")
        st.stop()

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, device = get_model(str(CHECKPOINT), CHECKPOINT.stat().st_mtime_ns, device_name)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    st.sidebar.header("Model and runtime")
    st.sidebar.write("**Architecture:** EfficientNet-B0 + CBAM")
    st.sidebar.write(f"**Device:** {device_name.upper()}")
    st.sidebar.write(f"**Input:** {IMAGE_SIZE} × {IMAGE_SIZE} RGB")
    st.sidebar.write(f"**Classes:** {len(CLASS_NAMES)}")
    st.sidebar.write(f"**Checkpoint:** {CHECKPOINT.as_posix()}")
    st.sidebar.write(f"**Checkpoint size:** {CHECKPOINT.stat().st_size / (1024 * 1024):.1f} MB")
    st.sidebar.write(f"**Last modified:** {datetime.fromtimestamp(CHECKPOINT.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}")

    prediction_tab, evaluation_tab, about_tab = st.tabs([
        "Inference workspace", "Model evaluation", "Model information"
    ])

    with prediction_tab:
        st.subheader("Batch MRI inference")
        st.caption("Upload one or more 2D MRI images. Each image is processed independently.")
        uploads = st.file_uploader(
            "Choose MRI images",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key="research_mri_uploads",
        )
        if st.button("Analyze uploaded images", type="primary", disabled=not uploads):
            results = []
            progress = st.progress(0, text="Preparing images...")
            for index, uploaded in enumerate(uploads):
                try:
                    image = Image.open(uploaded).convert("RGB")
                    tensor = PREPROCESS(image).unsqueeze(0).to(device)
                    model.eval()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        logits = model(tensor)
                        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    class_index = int(np.argmax(scores))
                    results.append({
                        "filename": uploaded.name,
                        "image": image.copy(),
                        "tensor": tensor.detach(),
                        "scores": scores,
                        "class_index": class_index,
                        "inference_ms": elapsed_ms,
                        "width": image.width,
                        "height": image.height,
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                    })
                except Exception as exc:
                    st.error(f"{uploaded.name}: {exc}")
                progress.progress((index + 1) / len(uploads), text=f"Processed {index + 1}/{len(uploads)}")
            st.session_state["neurofed_batch_results"] = results
            progress.empty()

        results = st.session_state.get("neurofed_batch_results", [])
        if results:
            rows = []
            for item in results:
                rows.append({
                    "Filename": item["filename"],
                    "Predicted dataset class": CLASS_NAMES[item["class_index"]].replace("_", " "),
                    "Top softmax score": item["scores"][item["class_index"]],
                    "Inference (ms)": item["inference_ms"],
                    "Image size": f'{item["width"]} × {item["height"]}',
                    "Processed at": item["timestamp"],
                })
            frame = pd.DataFrame(rows)
            st.subheader("Batch summary")
            total, avg_time, avg_score = st.columns(3)
            total.metric("Images analyzed", len(results))
            avg_time.metric("Mean inference time", f'{frame["Inference (ms)"].mean():.1f} ms')
            avg_score.metric("Mean top softmax score", f'{frame["Top softmax score"].mean():.1%}')
            st.dataframe(
                frame.style.format({"Top softmax score": "{:.2%}", "Inference (ms)": "{:.1f}"}),
                hide_index=True, use_container_width=True
            )

            st.subheader("Prediction distribution")
            distribution = frame["Predicted dataset class"].value_counts().reindex(
                [name.replace("_", " ") for name in CLASS_NAMES], fill_value=0
            )
            st.bar_chart(distribution)

            csv_bytes = frame.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download batch results (CSV)", csv_bytes,
                file_name="neurofed_batch_results.csv", mime="text/csv"
            )

            selected_name = st.selectbox(
                "Select an image for detailed explanation",
                options=[item["filename"] for item in results],
            )
            selected = next(item for item in results if item["filename"] == selected_name)
            score_cols = st.columns(len(CLASS_NAMES))
            for col, name, score in zip(score_cols, CLASS_NAMES, selected["scores"]):
                col.metric(name.replace("_", " "), f"{score:.1%}")
            left, right = st.columns(2)
            left.image(selected["image"], caption="Uploaded MRI", use_container_width=True)
            with st.spinner("Generating Grad-CAM explanation..."):
                cam = make_gradcam(model, selected["tensor"], selected["class_index"])
                overlay = make_overlay(selected["image"], cam)
            right.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
            st.caption(
                "Grad-CAM highlights image regions influencing this model output. "
                "It is not evidence of disease location or clinical reasoning."
            )
            pdf = build_pdf_report(
                selected["filename"],
                CLASS_NAMES[selected["class_index"]],
                selected["scores"],
                "Advanced clinical research dashboard",
                datetime.now(),
            )
            st.download_button(
                "Download selected-image PDF report", pdf,
                file_name="neurofed_research_report.pdf", mime="application/pdf"
            )
            if st.button("Clear current analysis"):
                st.session_state.pop("neurofed_batch_results", None)
                st.rerun()
        else:
            st.info("Upload MRI images and select **Analyze uploaded images** to populate the research workspace.")

    with evaluation_tab:
        show_evaluation_artifacts()

    with about_tab:
        st.subheader("Model card summary")
        st.write({
            "Architecture": "EfficientNet-B0 + CBAM",
            "Input preprocessing": "Resize to 224 × 224 RGB; ImageNet mean/std normalization",
            "Output classes": CLASS_NAMES,
            "Explanation": "Grad-CAM on the final EfficientNet feature block",
            "Checkpoint": CHECKPOINT.as_posix(),
            "Runtime": device_name.upper(),
        })
        st.markdown(
            "**Interpretation limits:** The class labels reflect the dataset's folder categories. "
            "Softmax scores are not calibrated clinical probabilities. Grad-CAM is a model "
            "attribution visualization, not a validated biomarker or proof of model reasoning."
        )
