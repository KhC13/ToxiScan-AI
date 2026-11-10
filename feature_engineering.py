
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

FEATURE_NAMES = [
    "MolWt",
    "LogP",
    "NumHDonors",
    "NumHAcceptors",
    "TPSA"
]


def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol)
    }


def create_feature_df(df):
    features = []

    for smi in df["smiles"]:
        features.append(smiles_to_features(smi))

    return pd.DataFrame(features, columns=FEATURE_NAMES)
