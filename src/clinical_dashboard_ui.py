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
    .stApp{background:#050d17;color:#dce8f4}
    [data-testid="stHeader"]{background:#050d17}
    [data-testid="stSidebar"]{background:#0a1725}
    h1,h2,h3,h4,p,label{color:#dce8f4}
    .ws-head{background:#081522;border:1px solid #18364a;border-radius:10px;padding:14px 18px;margin-bottom:10px}
    .eyebrow,.panel-title{color:#25c9df;font-size:11px;letter-spacing:1.7px;font-weight:700}
    .muted{color:#819bad;font-size:12px}
    .panel{background:#091724;border:1px solid #173448;border-radius:10px;padding:12px;margin-bottom:10px}
    .score-row{padding:7px 0;border-bottom:1px solid #142b3b;font-size:12px}
    .score-val{float:right;color:#36cce0;font-weight:700}
    div[data-testid="stMetric"]{background:#0b1d2b;border:1px solid #18384c;border-radius:8px;padding:9px}
    div[data-testid="stFileUploader"]{background:#0a1b29;border:1px dashed #23617a;border-radius:8px;padding:7px}
    </style>
    """, unsafe_allow_html=True)

    if not CHECKPOINT.exists():
        st.error("Checkpoint missing: artifacts/best_model.pth")
        st.stop()
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, device = get_model(str(CHECKPOINT), CHECKPOINT.stat().st_mtime_ns, device_name)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    st.markdown("""
    <div class="ws-head">
      <div class="eyebrow">NEUROFED-XAI / ADVANCED RESEARCH WORKSTATION</div>
      <div style="font-size:22px;font-weight:700;margin-top:5px">MRI Classification & Explainability</div>
      <div class="muted">EfficientNet-B0 + CBAM · Grad-CAM · Research interface</div>
    </div>
    """, unsafe_allow_html=True)
    st.warning("RESEARCH USE ONLY — This experimental model is not clinically validated. It cannot diagnose, screen, triage, or recommend treatment. Never use its output to make individual healthcare decisions.")

    left, center, right = st.columns([0.95, 2.25, 1.0], gap="small")
    with left:
        st.markdown('<div class="panel-title">INPUT & MODEL CONTROLS</div>', unsafe_allow_html=True)
        uploads = st.file_uploader("Upload 2D MRI images", type=["png","jpg","jpeg","bmp","tif","tiff"], accept_multiple_files=True, key="research_mri_uploads")
        if uploads:
            st.caption(f"{len(uploads)} image(s) selected")
            if st.button("Analyze MRI batch", type="primary", use_container_width=True):
                results=[]
                progress=st.progress(0, text="Preparing images...")
                for i, uploaded in enumerate(uploads):
                    try:
                        image=Image.open(uploaded).convert("RGB")
                        tensor=PREPROCESS(image).unsqueeze(0).to(device)
                        model.eval()
                        if device.type=="cuda": torch.cuda.synchronize()
                        start=time.perf_counter()
                        with torch.inference_mode():
                            scores=torch.softmax(model(tensor),dim=1)[0].cpu().numpy()
                        if device.type=="cuda": torch.cuda.synchronize()
                        elapsed=(time.perf_counter()-start)*1000
                        ci=int(np.argmax(scores))
                        results.append({"filename":uploaded.name,"image":image.copy(),"tensor":tensor.detach(),"scores":scores,"class_index":ci,"inference_ms":elapsed,"width":image.width,"height":image.height,"timestamp":datetime.now().isoformat(timespec="seconds")})
                    except Exception as exc:
                        st.error(f"{uploaded.name}: {exc}")
                    progress.progress((i+1)/len(uploads),text=f"Processed {i+1}/{len(uploads)}")
                st.session_state["neurofed_batch_results"]=results
                history=st.session_state.setdefault("neurofed_history",[])
                history.extend({"timestamp":x["timestamp"],"filename":x["filename"],"predicted_class":CLASS_NAMES[x["class_index"]],"top_score":float(x["scores"][x["class_index"]]),"inference_ms":float(x["inference_ms"])} for x in results)
                st.session_state["neurofed_history"]=history[-100:]
                st.rerun()
        st.divider()
        st.markdown('<div class="panel-title">MODEL STATUS</div>', unsafe_allow_html=True)
        st.write("**Architecture**  \nEfficientNet-B0 + CBAM")
        st.write(f"**Runtime**  \n{device_name.upper()}")
        st.write(f"**Input**  \n{IMAGE_SIZE} × {IMAGE_SIZE} RGB")
        st.write(f"**Classes**  \n{len(CLASS_NAMES)}")
        st.caption(f"Checkpoint: {CHECKPOINT.as_posix()}")
        st.caption(f"Size: {CHECKPOINT.stat().st_size/(1024*1024):.1f} MB")

    results=st.session_state.get("neurofed_batch_results",[])
    with center:
        st.markdown('<div class="panel-title">SCAN REVIEW & MODEL ATTRIBUTION</div>', unsafe_allow_html=True)
        if not results:
            st.info("Upload MRI images in the left panel and select Analyze MRI batch.")
            st.markdown('<div class="panel"><div class="eyebrow">WORKSPACE READY</div><p class="muted">The central workspace will display the uploaded scan and its computed Grad-CAM overlay. No synthetic brain rendering or anatomical region scores are used.</p></div>',unsafe_allow_html=True)
        else:
            names=[x["filename"] for x in results]
            active=st.selectbox("Active image",names,key="research_active_image")
            selected=next(x for x in results if x["filename"]==active)
            target=st.selectbox("Grad-CAM target class",list(range(len(CLASS_NAMES))),format_func=lambda i:CLASS_NAMES[i].replace("_"," "),index=selected["class_index"],key="research_gradcam_class",help="Selects the class score to explain; it does not change the prediction.")
            alpha=st.slider("Attribution overlay strength",0.10,0.80,0.42,0.02)
            a,b=st.columns(2,gap="small")
            a.image(selected["image"],caption="SOURCE MRI IMAGE",use_container_width=True)
            with st.spinner("Computing Grad-CAM attribution..."):
                cam=make_gradcam(model,selected["tensor"],target)
                heat=(matplotlib.colormaps["jet"](cam)[...,:3]*255).astype(np.uint8)
                base=np.asarray(selected["image"].resize((IMAGE_SIZE,IMAGE_SIZE))).astype(np.float32)
                overlay=Image.fromarray(np.clip((1-alpha)*base+alpha*heat,0,255).astype(np.uint8))
            b.image(overlay,caption="GRAD-CAM ATTRIBUTION OVERLAY",use_container_width=True)
            st.caption("The heatmap highlights image features influencing the selected model score. It does not identify disease, anatomical regions, or validated biomarkers.")
            st.markdown('<div class="panel-title">CLASSIFICATION OUTPUT</div>',unsafe_allow_html=True)
            c1,c2,c3=st.columns(3)
            c1.metric("Predicted dataset label",CLASS_NAMES[selected["class_index"]].replace("_"," "))
            c2.metric("Top softmax score",f'{selected["scores"][selected["class_index"]]:.1%}')
            c3.metric("Inference time",f'{selected["inference_ms"]:.1f} ms')
            st.caption("Softmax score is not a calibrated probability, diagnostic confidence, or measure of clinical reliability.")
            score_df=pd.DataFrame({"Dataset class":[n.replace("_"," ") for n in CLASS_NAMES],"Softmax score":[float(v) for v in selected["scores"]]}).sort_values("Softmax score",ascending=False)
            st.bar_chart(score_df.set_index("Dataset class"))
            pdf=build_pdf_report(selected["filename"],CLASS_NAMES[selected["class_index"]],selected["scores"],"Advanced clinical research dashboard",datetime.now())
            st.download_button("Download selected-image PDF report",pdf,"neurofed_research_report.pdf","application/pdf")

    with right:
        st.markdown('<div class="panel-title">MODEL ANALYSIS</div>',unsafe_allow_html=True)
        if results:
            active=st.session_state.get("research_active_image",results[0]["filename"])
            selected=next((x for x in results if x["filename"]==active),results[0])
            st.markdown("**Class score distribution**")
            for i in np.argsort(selected["scores"])[::-1]:
                name=CLASS_NAMES[i].replace("_"," ")
                value=float(selected["scores"][i])
                st.markdown(f'<div class="score-row">{name}<span class="score-val">{value:.1%}</span></div>',unsafe_allow_html=True)
                st.progress(value)
            st.divider()
            st.markdown("**Attribution notes**")
            target_idx=st.session_state.get("research_gradcam_class",selected["class_index"])
            st.caption(f"Explained output: {CLASS_NAMES[target_idx].replace('_',' ')}")
            st.caption("Grad-CAM is a model attribution method, not a clinical explanation.")
            st.divider()
            st.markdown("**Research workflow**")
            st.info("Review the original scan and radiology report with a qualified professional.")
            st.info("Validate model performance on an independent, representative cohort.")
            st.info("Do not use this prototype to guide care or treatment.")
        else:
            st.markdown("**Waiting for scan input**")
            st.caption("Model scores and attribution details appear here after analysis.")
            st.info("No diagnostic interpretation is generated.")

    st.divider()
    with st.expander("Batch comparison & session history"):
        if results:
            names=[x["filename"] for x in results]
            chosen=st.multiselect("Compare up to four images",names,default=names[:min(2,len(names))])
            if len(chosen)>4:
                st.warning("Select no more than four images; showing the first four.")
                chosen=chosen[:4]
            if chosen:
                cols=st.columns(len(chosen)); rows=[]
                for col,name in zip(cols,chosen):
                    item=next(x for x in results if x["filename"]==name)
                    with col:
                        st.image(item["image"],caption=name,use_container_width=True)
                        st.write(CLASS_NAMES[item["class_index"]].replace("_"," "))
                    rows.append({"Image":name,**{k.replace("_"," "):float(v) for k,v in zip(CLASS_NAMES,item["scores"])}})
                st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        history=st.session_state.get("neurofed_history",[])
        if history:
            hist=pd.DataFrame(history).sort_values("timestamp",ascending=False)
            st.dataframe(hist,hide_index=True,use_container_width=True)
            st.download_button("Export session history (CSV)",hist.to_csv(index=False).encode("utf-8"),"neurofed_session_history.csv","text/csv")
            if st.button("Clear session history"):
                st.session_state.pop("neurofed_history",None); st.rerun()
        else:
            st.caption("History is temporary and appears after analyses.")

    with st.expander("Held-out model evaluation"):
        show_evaluation_artifacts()

    with st.expander("Federated-learning experiment monitor"):
        st.caption("This reads supplied experiment artifacts; it does not invent client results.")
        candidates=[Path("artifacts/federated_history.csv"),Path("federated/results/federated_history.csv"),Path("artifacts/federated_metrics.json"),Path("federated/results/metrics.json")]
        available=next((p for p in candidates if p.exists()),None)
        if available is None:
            st.info("No federated experiment history is bundled with this deployment. Add a federated_history.csv or federated_metrics.json artifact to display actual results.")
        elif available.suffix.lower()==".csv":
            try:
                fed=pd.read_csv(available); st.dataframe(fed,hide_index=True,use_container_width=True)
                numeric=fed.select_dtypes(include="number").columns.tolist()
                metrics=[n for n in ("validation_accuracy","train_loss","macro_f1") if n in numeric]
                if "round" in fed.columns and metrics:
                    metric=st.selectbox("Federated metric",metrics); st.line_chart(fed.groupby("round")[metric].mean().to_frame())
            except Exception as exc: st.error(f"Could not read federated history: {exc}")
        else:
            try: st.json(json.loads(available.read_text(encoding="utf-8")))
            except Exception as exc: st.error(f"Could not read federated metrics: {exc}")

    with st.expander("Model card & interpretation limits"):
        st.write({"Architecture":"EfficientNet-B0 + CBAM","Input":"224 × 224 RGB; ImageNet normalization","Classes":CLASS_NAMES,"Explanation":"Grad-CAM on final EfficientNet feature block","Checkpoint":CHECKPOINT.as_posix(),"Runtime":device_name.upper()})
        st.markdown("Dataset labels are not diagnoses. Softmax scores are not calibrated clinical probabilities. Grad-CAM is an attribution visualization, not a validated biomarker or proof of model reasoning.")
