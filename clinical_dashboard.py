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
from src.cbam_inference import CLASS_NAMES, load_model
from src.report import build_pdf_report
from src.brain_view import render_interactive_brain

st.set_page_config(page_title="NeuroFed-XAI | Clinical Research", page_icon="🧠", layout="wide")
st.markdown("""<style>.stApp{background:#0b1220;color:#e5edf7}[data-testid="stSidebar"]{background:#111c2e}[data-testid="stMetric"]{background:#16243a;padding:16px;border:1px solid #263b59;border-radius:12px}h1,h2,h3,p,label{color:#e5edf7}</style>""", unsafe_allow_html=True)
st.title("NEUROFED-XAI")
st.caption("CLINICAL RESEARCH DASHBOARD · EfficientNet-B0 + CBAM · Grad-CAM")
st.warning("Research prototype only — not a medical device. Never use for diagnosis, screening, triage, or treatment.")
st.subheader("Interactive 3D brain view")
st.caption("Illustrative anatomical-style model only; not a patient-specific reconstruction or diagnostic visualization.")
render_interactive_brain(height=540)
CHECKPOINT=Path("artifacts/best_model.pth"); SIZE=224
PREPROCESS=transforms.Compose([transforms.Resize((SIZE,SIZE)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
@st.cache_resource
def get_model(path,mtime,device_name):
    device=torch.device(device_name); return load_model(path,device),device
def explain(model,x,idx):
    a,g={},{}
    def hook(_m,_i,out):
        a["v"]=out; out.register_hook(lambda grad:g.__setitem__("v",grad))
    h=model.features[-1].register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True); logits=model(x); logits[:,idx].sum().backward()
        w=g["v"].mean((2,3),keepdim=True); cam=F.relu((w*a["v"]).sum(1,keepdim=True))
        cam=F.interpolate(cam,(SIZE,SIZE),mode="bilinear",align_corners=False)[0,0].detach().cpu().numpy()
        return (cam-cam.min())/(cam.max()-cam.min()+1e-8)
    finally: h.remove()
def overlay(image,cam):
    heat=(matplotlib.colormaps["jet"](cam)[...,:3]*255).astype(np.uint8); base=np.asarray(image.resize((SIZE,SIZE))).astype(np.float32)
    return Image.fromarray(np.clip(.6*base+.4*heat,0,255).astype(np.uint8))
if not CHECKPOINT.exists(): st.error("Checkpoint missing: artifacts/best_model.pth"); st.stop()
device_name="cuda" if torch.cuda.is_available() else "cpu"
try: model,device=get_model(str(CHECKPOINT),CHECKPOINT.stat().st_mtime_ns,device_name)
except Exception as exc: st.exception(exc); st.stop()
st.sidebar.header("Runtime"); st.sidebar.write(f"Device: **{device_name.upper()}**"); st.sidebar.write("Architecture: EfficientNet-B0 + CBAM"); st.sidebar.write("Input: 224 × 224 RGB")
uploaded=st.file_uploader("Upload 2D MRI",type=["png","jpg","jpeg","bmp","tif","tiff"])
if uploaded:
    try: image=Image.open(uploaded).convert("RGB")
    except Exception as exc: st.error(str(exc)); st.stop()
    x=PREPROCESS(image).unsqueeze(0).to(device)
    with st.spinner("Running inference and explainability..."):
        model.eval()
        with torch.no_grad(): scores=torch.softmax(model(x),dim=1)[0].cpu().numpy()
        idx=int(scores.argmax()); cam=explain(model,x,idx); heat=overlay(image,cam)
    c1,c2,c3=st.columns(3); c1.metric("Predicted class",CLASS_NAMES[idx].replace("_"," ")); c2.metric("Top softmax score",f"{scores[idx]:.2%}"); c3.metric("Inference device",device_name.upper())
    st.caption("Softmax scores are not calibrated clinical probabilities.")
    a,b=st.columns(2); a.image(image,caption="Input MRI",use_container_width=True); b.image(heat,caption="Grad-CAM overlay",use_container_width=True)
    st.subheader("All-class score distribution")
    df=pd.DataFrame({"Dataset class":[n.replace("_"," ") for n in CLASS_NAMES],"Softmax score":scores}).sort_values("Softmax score",ascending=False)
    st.bar_chart(df.set_index("Dataset class")); st.dataframe(df.style.format({"Softmax score":"{:.2%}"}),hide_index=True,use_container_width=True)
    st.download_button("Download PDF research report",build_pdf_report(uploaded.name,CLASS_NAMES[idx],scores,"Clinical research dashboard",datetime.now()),file_name="neurofed_research_report.pdf",mime="application/pdf")
