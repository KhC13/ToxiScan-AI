import streamlit as st
st.set_page_config(page_title="ToxiScan-AI", layout="centered")

import numpy as np
import shap
from rdkit.Chem import Draw
import matplotlib.pyplot as plt
import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors

# CSS loader
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🧪 ToxiScan-AI")
theme = st.sidebar.selectbox("🎨 Theme", ["Dark", "Light"])

# ✅ STEP 1: Theme colors define FIRST
if theme == "Dark":
    bg_color = "#0E1117"
    text_color = "white"
    sidebar_color = "#111"
    card_bg = "rgba(255,255,255,0.05)"
else:
    bg_color = "white"
    text_color = "black"
    sidebar_color = "#f0f0f0"
    card_bg = "rgba(0,0,0,0.05)"

# ✅ STEP 2: CSS variables inject AFTER
st.markdown(f"""
<style>
:root {{
    --bg-color: {bg_color};
    --text-color: {text_color};
    --sidebar-color: {sidebar_color};
    --card-bg: {card_bg};
}}
</style>
""", unsafe_allow_html=True)

# ✅ STEP 3: Load external CSS
load_css()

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

### 🧪 Examples:
- Ethanol → `CCO`
- Aspirin → `CC(=O)OC1=CC=CC=C1C(=O)O`
- Benzene → `C1=CC=CC=C1`

### ⚠️ Tips:
- No spaces
- Case-sensitive
- Use correct bonds (=, #)

👉 Try small molecules first!
""")


# Page config (AFTER import)
st.set_page_config(page_title="ToxiScan-AI", layout="centered")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

explainer = shap.Explainer(model)

# Feature importance graph
feature_names = ["MolWt", "LogP", "HDonors", "HAcceptors"]
importances = model.feature_importances_

# Feature function
def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return np.array([[
    Descriptors.MolWt(mol),
    Descriptors.MolLogP(mol),
    Descriptors.NumHDonors(mol),
    Descriptors.NumHAcceptors(mol)
]])

# UI
if menu == "Predict":
    st.title("🧪 ToxiScan-AI Dashboard")
    st.markdown("AI-powered drug toxicity prediction with explainable insights")

    st.markdown("---")

    # INPUT
    smiles = st.text_input("🔬 Enter SMILES", placeholder="e.g. CCO")

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        predict_btn = st.button("🚀 Predict")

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
                proba = model.predict_proba(features)[0][1]
                mol = Chem.MolFromSmiles(smiles)

                # 🔥 CARD START
                st.markdown('<div class="card">', unsafe_allow_html=True)

                # 🔥 METRICS (STEP 3)
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Toxicity Risk", f"{proba:.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Confidence", f"{(proba if proba>0.5 else 1-proba):.2f}")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Prediction", "Toxic" if proba > 0.5 else "Safe")
                    st.markdown('</div>', unsafe_allow_html=True)

                st.markdown("### 🎯 Prediction Result")

                # RESULT
                if proba > 0.5:
                    st.error(f"⚠️ Toxic Probability: {proba:.2f}")
                else:
                    st.success(f"✅ Non-Toxic Probability: {1 - proba:.2f}")

                st.progress(int(proba * 100))

                st.markdown("---")

                # STRUCTURE + PROPERTIES
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("🧬 Molecule Structure")
                    img = Draw.MolToImage(mol, size=(300, 300))
                    st.image(img)

                with col2:
                    st.subheader("📊 Molecular Properties")
                    st.write({
                        "Molecular Weight": round(Descriptors.MolWt(mol), 2),
                        "LogP": round(Descriptors.MolLogP(mol), 2),
                        "H-Bond Donors": Descriptors.NumHDonors(mol),
                        "H-Bond Acceptors": Descriptors.NumHAcceptors(mol)
                    })

                st.markdown("---")

                # 🔥 SHAP CARD (STEP 4)
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("🧠 Model Explanation")

                try:
                    shap_values = explainer(features)
                    values = shap_values.values

                    if len(values.shape) == 3:
                        values = values[0]

                    if values.shape[1] == 2:
                        values = values[:, 1]

                    fig_shap, ax = plt.subplots()
                    ax.barh(feature_names, values)
                    ax.set_title("Feature Contribution")
                    st.pyplot(fig_shap)

                except:
                    st.warning("SHAP explanation not available")

                st.markdown('</div>', unsafe_allow_html=True)

                # 🔥 FEATURE IMPORTANCE CARD
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("📊 Model Feature Importance")

                fig, ax = plt.subplots()
                ax.bar(feature_names, importances)
                ax.set_title("Global Feature Importance")
                st.pyplot(fig)

                st.markdown('</div>', unsafe_allow_html=True)

                # 🔥 CARD END
                st.markdown('</div>', unsafe_allow_html=True)