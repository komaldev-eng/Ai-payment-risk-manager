import pandas as pd
import joblib

print("=" * 60)
print("PAYMENT RISK MANAGER - EXPLAINABLE AI")
print("=" * 60)

# Load model
model = joblib.load("models/random_forest.pkl")

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")

# Get feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X_test.columns
)

# Sort from highest to lowest
importance = importance.sort_values(ascending=False)

print("\nTOP 10 RISK FACTORS")
print("=" * 60)

print(importance.head(10).to_string())

# Save feature importance
importance.to_csv(
    "data/processed/feature_importance.csv",
    header=["importance"]
)

print("\nFeature importance saved to:")
print("data/processed/feature_importance.csv")

print("\n" + "=" * 60)
print("EXPLAINABLE AI COMPLETED")
print("=" * 60)