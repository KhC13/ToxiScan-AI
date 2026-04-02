import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("data/archive/tox21.csv")

# Drop missing values
df = df.dropna(subset=["smiles", "SR-HSE"])

# Function to convert SMILES → features
def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol)
    ]

# Apply feature extraction
features = []
labels = []

for i, row in df.iterrows():
    f = featurize(row["smiles"])
    if f is not None:
        features.append(f)
        labels.append(row["SR-HSE"])

# Convert to DataFrame
X = pd.DataFrame(features)
y = pd.Series(labels)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("✅ Training complete!")