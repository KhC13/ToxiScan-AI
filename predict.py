import joblib
from rdkit import Chem
from rdkit.Chem import Descriptors

model = joblib.load("model.pkl")
with open("threshold.txt", "r") as file:
    threshold = float(file.read())

def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return [[
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol)
    ]]

# Example input
smiles = input("Enter SMILES: ")

features = featurize(smiles)

if features:
    pred = model.predict(features)
    print("Toxicity:", pred[0])
else:
    print("Invalid SMILES")