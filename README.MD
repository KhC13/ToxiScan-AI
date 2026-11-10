# 🧪 ToxiScan-AI
### Explainable Machine Learning for Molecular Assay Activity Prediction

ToxiScan-AI is a machine learning-based application that predicts whether a chemical molecule is likely to be **Active or Inactive for the SR-HSE assay endpoint** using its SMILES representation.

The application combines molecular descriptor extraction, a Random Forest classifier, and SHAP-based explainability to provide interpretable predictions through an interactive Streamlit dashboard.

> **Note:** ToxiScan-AI predicts activity for a specific Tox21 assay endpoint (SR-HSE). It does not determine whether a drug or chemical is universally safe or toxic.

---

## ✨ Features

- **SMILES-based Prediction:** Enter a molecular SMILES string to obtain an assay activity prediction.
- **Molecular Visualization:** Generate 2D molecular structure representations using RDKit.
- **Molecular Descriptor Extraction:** Calculate five physicochemical descriptors.
- **Random Forest Classification:** Predict SR-HSE assay activity using a trained machine learning model.
- **Threshold Optimization:** Select a classification threshold using validation-set F1-score.
- **SHAP Explainability:** Understand how individual molecular features contribute to a prediction.
- **Global Feature Importance:** Visualize the features used by the trained Random Forest model.
- **Interactive Dashboard:** Explore predictions through a Streamlit interface with Dark and Light themes.
- **Input Validation:** Handle invalid SMILES strings before making predictions.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Cheminformatics | RDKit |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Model Serialization | Joblib |
| Frontend / Dashboard | Streamlit |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["User Input: SMILES"] --> B["SMILES Validation"]
    B --> C["RDKit Molecular Parsing"]
    C --> D["Molecular Descriptor Extraction"]
    D --> E["Feature DataFrame"]
    E --> F["Trained Random Forest Model"]
    F --> G["Activity Probability"]
    G --> H["Optimized Threshold"]
    H --> I["Active / Inactive Prediction"]
    E --> J["SHAP Explainer"]
    J --> K["Feature Contribution Plot"]
    F --> L["Global Feature Importance"]
    I --> M["Streamlit Dashboard"]
    K --> M
    L --> M
```

---

## 🧬 Molecular Feature Engineering

ToxiScan-AI extracts five molecular descriptors from the input SMILES string using RDKit.

| Feature | Description |
|---|---|
| MolWt | Molecular weight of the molecule |
| LogP | Estimated octanol-water partition coefficient |
| NumHDonors | Number of hydrogen bond donors |
| NumHAcceptors | Number of hydrogen bond acceptors |
| TPSA | Topological Polar Surface Area |

These descriptors represent selected physicochemical characteristics of molecules and are used as input features for the classification model.

---

## 🤖 Machine Learning Methodology

### 1. Dataset Preparation

The project uses a Tox21 dataset containing molecular SMILES representations and the `SR-HSE` assay endpoint.

After preprocessing:

- Missing SMILES values and endpoint labels were removed.
- Endpoint labels were converted to numeric values.
- Only binary labels (0 and 1) were retained.
- Molecular descriptors were extracted using RDKit.

**Processed dataset:**

| Parameter | Value |
|---|---:|
| Total samples | 6,467 |
| Molecular features | 5 |
| Inactive samples (0) | 6,095 |
| Active samples (1) | 372 |

The dataset exhibits class imbalance, with substantially fewer active samples.

### 2. Dataset Splitting

The dataset was divided using stratified sampling:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 3,879 | 60% |
| Validation | 1,294 | 20% |
| Testing | 1,294 | 20% |

Random state: `42`

### 3. Model Training

A Random Forest Classifier was trained with the following configuration:

```python
RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
```

The `class_weight="balanced"` parameter helps account for the imbalance between active and inactive samples.

### 4. Classification Threshold Optimization

Instead of relying exclusively on the default classification threshold of 0.5, the validation dataset was used to select a threshold that maximizes the F1-score.

Selected threshold:

`0.2942`

The final classification is based on:

- Probability ≥ 0.2942 → Active
- Probability < 0.2942 → Inactive

---

## 📊 Model Evaluation

The trained model was evaluated on the held-out test set using the optimized threshold.

### Performance Metrics

| Metric | Test Result |
|---|---:|
| Accuracy | 87.33% |
| Precision | 15.91% |
| Recall | 28.38% |
| F1-score | 20.39% |
| ROC-AUC | 0.7032 |
| PR-AUC (Average Precision) | 0.1417 |

### Confusion Matrix

```text
                 Predicted
                 Inactive  Active

Actual Inactive    1109     111
Actual Active        53      21
```

### Threshold Comparison

| Metric | Default (0.5) | Optimized (0.2942) |
|---|---:|---:|
| Precision | 24.00% | 15.91% |
| Recall | 16.22% | 28.38% |
| F1-score | 19.35% | 20.39% |

Threshold optimization increased recall while reducing precision, resulting in a modest improvement in F1-score.

**Interpretation:** The model identifies some additional active compounds at the cost of more false positives. The results also indicate that the model has limitations in detecting the minority active class.

---

## 🧠 Explainable AI (SHAP)

ToxiScan-AI integrates SHAP (SHapley Additive exPlanations) to explain individual model predictions.

SHAP values indicate how each molecular descriptor contributes to the model's output for a particular class.

- Positive SHAP values push the prediction towards the Active class.
- Negative SHAP values push the prediction away from the Active class.

### Global Feature Importance

The trained Random Forest model produced the following impurity-based feature importance scores:

| Feature | Importance |
|---|---:|
| LogP | 0.3574 |
| MolWt | 0.2871 |
| TPSA | 0.2188 |
| NumHAcceptors | 0.0768 |
| NumHDonors | 0.0599 |

LogP has the highest feature importance in the trained model, followed by MolWt and TPSA.

**Note:** Global Random Forest feature importance and SHAP values are different measures. Feature importance does not establish a causal relationship between molecular properties and assay activity.

---

## 📸 Application Screenshots

Add your actual dashboard screenshots to the `screenshots/` directory and update the paths below.

### Prediction Dashboard

![ToxiScan-AI Dashboard](screenshots/dashboard.png)

### Molecular Structure and Properties

![Molecular Visualization](screenshots/molecule.png)

### SHAP Model Explanation

![SHAP Explanation](screenshots/shap.png)

### Global Feature Importance

![Feature Importance](screenshots/feature-importance.png)

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/KhC13/ToxiScan-AI.git
cd ToxiScan-AI
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the dataset in the following location:

```text
data/
└── archive/
    └── tox21.csv
```

### 5. Train the Model

```bash
python train.py
```

This generates:

- `model.pkl` — trained Random Forest model
- `threshold.txt` — optimized classification threshold

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

---

## 📁 Project Structure

```text
ToxiScan-AI/
│
├── app.py
├── train.py
├── feature_engineering.py
├── style.css
├── model.pkl
├── threshold.txt
├── requirements.txt
│
├── data/
│   └── archive/
│       └── tox21.csv
│
├── screenshots/
│   ├── dashboard.png
│   ├── molecule.png
│   ├── shap.png
│   └── feature-importance.png
│
├── README.md
└── .gitignore
```

---

## ⚠️ Limitations

- The model predicts only the SR-HSE assay endpoint, not overall drug toxicity.
- The dataset has a significant class imbalance.
- The model uses five molecular descriptors and does not capture all structural or biological characteristics.
- The optimized threshold improves recall but also increases false positives.
- Predicted probabilities should not be interpreted as calibrated confidence or clinical risk.
- Predictions require experimental validation before any scientific or practical conclusions.

---

## 🚀 Future Improvements

- Explore additional molecular fingerprints and chemical descriptors.
- Evaluate alternative classification algorithms.
- Improve minority-class detection.
- Perform hyperparameter optimization and cross-validation.
- Explore calibration of predicted probabilities.
- Add comparisons between multiple machine learning models.
- Improve molecular-level explainability and visualization.

---

## 👩‍💻 Author

**Khushi Chhakara**

GitHub: [@KhC13](https://github.com/KhC13)

Project: [ToxiScan-AI](https://github.com/KhC13/ToxiScan-AI)

---

*Built using Python, Machine Learning, RDKit, SHAP and Streamlit.*
