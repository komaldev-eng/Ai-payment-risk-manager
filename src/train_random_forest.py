import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load Data
# --------------------------------------------------

print("=" * 60)
print("PAYMENT RISK MANAGER - RANDOM FOREST")
print("=" * 60)

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("\nTraining data:")
print(X_train.shape)

print("\nTesting data:")
print(X_test.shape)


# --------------------------------------------------
# 3. Create Random Forest
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 4. Train
# --------------------------------------------------

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 5. Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 6. Classification Report
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        digits=4
    )
)


# --------------------------------------------------
# 7. Confusion Matrix
# --------------------------------------------------

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)

print(cm)


# --------------------------------------------------
# 8. ROC-AUC
# --------------------------------------------------

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\nROC-AUC:", round(roc_auc, 4))


# --------------------------------------------------
# 9. PR-AUC
# --------------------------------------------------

pr_auc = average_precision_score(
    y_test,
    y_probability
)

print("PR-AUC:", round(pr_auc, 4))


# --------------------------------------------------
# 10. Feature Importance
# --------------------------------------------------

feature_importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print("\n" + "=" * 60)
print("TOP 10 IMPORTANT FEATURES")
print("=" * 60)

print(feature_importance.head(10))


# --------------------------------------------------
# 11. Save Model
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "random_forest.pkl"
)

print("\nModel saved to:")
print("models/random_forest.pkl")


print("\n" + "=" * 60)
print("RANDOM FOREST COMPLETED")
print("=" * 60)