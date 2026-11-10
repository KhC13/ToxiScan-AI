
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

from feature_engineering import smiles_to_features, FEATURE_NAMES


# 1. Load and clean dataset

df = pd.read_csv("data/archive/tox21.csv")

df = df.dropna(subset=["smiles", "SR-HSE"])
df["SR-HSE"] = pd.to_numeric(df["SR-HSE"], errors="coerce")
df = df.dropna(subset=["SR-HSE"])
df = df[df["SR-HSE"].isin([0, 1])]


# 2. Feature extraction

features = []
labels = []

for i, row in df.iterrows():
    f = smiles_to_features(row["smiles"])

    if f is not None:
        features.append(f)
        labels.append(int(row["SR-HSE"]))

X = pd.DataFrame(features, columns=FEATURE_NAMES)
y = pd.Series(labels)

print("Dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts())


# 3. Train, validation and test split

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 4. Train Random Forest

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# 5. Find best threshold using validation data

class_index = list(model.classes_).index(1)

val_proba = model.predict_proba(X_val)[:, class_index]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_proba
)

f1_scores = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_scores.argmax()
best_threshold = thresholds[best_index]

print("\nVALIDATION RESULTS")
print("----------------------")
print("Best Threshold:", round(best_threshold, 4))
print("Validation F1:", round(f1_scores[best_index], 4))


# 6. Final evaluation on unseen test data

test_proba = model.predict_proba(X_test)[:, class_index]

y_pred = (test_proba >= best_threshold).astype(int)

default_pred = (test_proba >= 0.5).astype(int)

print("\nDEFAULT THRESHOLD (0.5)")
print("----------------------")
print("Precision:", precision_score(y_test, default_pred, zero_division=0))
print("Recall:", recall_score(y_test, default_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, default_pred, zero_division=0))

print("\nOPTIMIZED THRESHOLD")
print("----------------------")
print("Threshold:", round(best_threshold, 4))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))


print("\nTEST SET EVALUATION")
print("----------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("PR-AUC (Average Precision):",
      average_precision_score(y_test, test_proba))

print("ROC-AUC:",
      roc_auc_score(y_test, test_proba))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# 7. Feature importance

print("\nFEATURE IMPORTANCE")
print("----------------------")

for name, importance in zip(FEATURE_NAMES, model.feature_importances_):
    print(name, ":", round(importance, 4))


# 8. Save model and selected threshold

joblib.dump(model, "model.pkl")

with open("threshold.txt", "w") as file:
    file.write(str(best_threshold))

print("\nModel training complete!")
print("Model saved as model.pkl")
print("Threshold saved as threshold.txt")
