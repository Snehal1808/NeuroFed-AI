import streamlit as st
from src.clinical_dashboard_ui import render_dashboard

st.set_page_config(page_title="NeuroFed-XAI | Research Dashboard", page_icon="🧠", layout="wide")
render_dashboard()
