import streamlit as st
st.set_page_config(page_title="ToxiScan-AI", layout="centered")

import shap
from rdkit import Chem
from rdkit.Chem import Draw
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import numpy as np
from itables.streamlit import interactive_table

from feature_engineering import smiles_to_features, FEATURE_NAMES

# CSS loader
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("ToxiScan-AI")
theme = st.sidebar.selectbox("Theme", ["Dark", "Light"])

# ✅ STEP 1: Theme colors define FIRST
if theme == "Dark":
    bg_color = "#0E1117"
    text_color = "#E5E7EB"
    sidebar_color = "#111827"
    card_bg = "rgba(255,255,255,0.05)"
    input_bg = "#1F2937"
    muted_color = "#9CA3AF"
    accent = "#8B5CF6"

else:
    bg_color = "#F8FAFC"
    text_color = "#1E293B"
    sidebar_color = "#FFFFFF"
    card_bg = "rgba(255,255,255,0.85)"
    input_bg = "#FFFFFF"
    muted_color = "#64748B"
    accent = "#6D28D9"

# STEP 2: Load external CSS
load_css()

# STEP 3: Inject theme variables AFTER external CSS
st.markdown(f"""
<style>
:root {{
    --bg-color: {bg_color};
    --text-color: {text_color};
    --sidebar-color: {sidebar_color};
    --card-bg: {card_bg};
    --input-bg: {input_bg};
    --muted-color: {muted_color};
    --accent: {accent};
}}
</style>
""", unsafe_allow_html=True)

# Menu
menu = st.sidebar.radio("Navigation", ["Predict", "Guide", "About"])


if menu == "Guide":
    st.title("📘 How to Write SMILES")

    st.markdown("""
### 🧬 What is SMILES?
SMILES is a way to represent molecules using text.

### ✍️ Basic Rules:
- C = Carbon
- O = Oxygen
- N = Nitrogen
- = means double bond
- () for branches

###  Examples:
- Ethanol → `CCO`
- Aspirin → `CC(=O)OC1=CC=CC=C1C(=O)O`
- Benzene → `C1=CC=CC=C1`

### ⚠️ Tips:
- No spaces
- Case-sensitive
- Use correct bonds (=, #)

>>> Try small molecules first!
""")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

with open("threshold.txt", "r") as file:
    threshold = float(file.read())

explainer = shap.Explainer(model)

# Feature importance graph
feature_names = FEATURE_NAMES

def featurize(smiles):
    result = smiles_to_features(smiles)

    if result is None:
        return None

    return pd.DataFrame([result], columns=FEATURE_NAMES)
importances = model.feature_importances_

# UI
if menu == "Predict":
    st.title(" ToxiScan-AI Dashboard")
    st.markdown("AI-powered drug toxicity prediction with explainable insights")

    st.markdown("---")

    # INPUT
    smiles = st.text_input("🔬 Enter SMILES", placeholder="e.g. CCO")

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        predict_btn = st.button("Predict")

    with col_btn2:
        st.markdown("Try: `CCO`, `C1=CC=CC=C1`")

    st.markdown("---")

    if predict_btn:
        if smiles.strip() == "":
            st.warning("Please enter a SMILES string")

        else:
            features = featurize(smiles)

            if features is None:
                st.error("❌ Invalid SMILES format")

            else:
                class_index = list(model.classes_).index(1)
                proba = model.predict_proba(features)[0][class_index]

                prediction = 1 if proba >= threshold else 0
                mol = Chem.MolFromSmiles(smiles)

                # 🔥 CARD START
                st.markdown('<div class="card">', unsafe_allow_html=True)

                # 🔥 METRICS (STEP 3)
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("SR-HSE Activity Probability", f"{proba * 100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Classification Threshold", f"{threshold:.4f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Prediction", "Active" if prediction == 1 else "Inactive")
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown("###  Prediction Result")

                # RESULT
                if prediction == 1:
                    st.error("Predicted Active for SR-HSE")
                else:
                    st.success("Predicted Inactive for SR-HSE")

                st.caption("SR-HSE Activity Probability")

                st.progress(int(proba * 100))

                st.markdown("---")

                # STRUCTURE + PROPERTIES
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader(" Molecule Structure")
                    img = Draw.MolToImage(mol, size=(300, 300))
                    st.image(img)

                with col2:
                    st.subheader(" Molecular Properties")
                    st.write(features.iloc[0].round(2).to_dict())

                st.markdown("---")

                # 🔥 SHAP CARD (STEP 4)
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader(" Model Explanation")

                try:
                    shap_values = explainer(features)
                    values = np.asarray(shap_values.values)

                    if values.ndim == 3:
                        values = values[0, :, class_index]

                    elif values.ndim == 2:
                        if values.shape[0] == 1:
                            values = values[0]
                        elif values.shape[0] == len(feature_names):
                            values = values[:, class_index]

                    if len(values) != len(feature_names):
                        raise ValueError("Unexpected SHAP output dimensions")

                    fig_shap, ax = plt.subplots(figsize=(8, 4))

                    colors = ["#2ecc71" if x > 0 else "#e74c3c" for x in values]

                    ax.barh(feature_names, values, color=colors)
                    ax.axvline(0, color="black", linewidth=0.8)
                    ax.set_title("Feature Contribution Towards SR-HSE Activity")
                    ax.set_xlabel("SHAP Value")
                    ax.invert_yaxis()

                    plt.tight_layout()
                    st.pyplot(fig_shap)
                    plt.close(fig_shap)

                except Exception as e:
                    st.warning(f"SHAP explanation not available: {e}")

                st.markdown('</div>', unsafe_allow_html=True)

                # 🔥 FEATURE IMPORTANCE CARD
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader(" Model Feature Importance")

                fig, ax = plt.subplots(figsize=(9, 4))

                ax.bar(feature_names, importances)

                ax.set_title("Global Feature Importance")
                ax.set_ylabel("Importance Score")
                ax.set_xlabel("Molecular Features")

                plt.xticks(rotation=20, ha="right")
                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                st.markdown('</div>', unsafe_allow_html=True)

                # 🔥 CARD END
                st.markdown('</div>', unsafe_allow_html=True)