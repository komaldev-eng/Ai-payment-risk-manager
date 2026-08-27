import pandas as pd
import joblib

print("=" * 60)
print("PAYMENT RISK MANAGER - RISK SCORING")
print("=" * 60)

# Load model
model = joblib.load("models/random_forest.pkl")

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

# Fraud probability
fraud_probability = model.predict_proba(X_test)[:, 1]

# Convert probability to risk score (0-100)
risk_score = fraud_probability * 100


def get_risk_level(score):

    if score < 30:
        return "LOW"

    elif score < 70:
        return "MEDIUM"

    else:
        return "HIGH"


def get_decision(score):

    if score < 30:
        return "APPROVE"

    elif score < 70:
        return "REVIEW"

    else:
        return "BLOCK"


# Create results
results = pd.DataFrame({
    "actual_fraud": y_test,
    "fraud_probability": fraud_probability,
    "risk_score": risk_score
})

results["risk_level"] = results["risk_score"].apply(
    get_risk_level
)

results["decision"] = results["risk_score"].apply(
    get_decision
)

print("\nSample Risk Scores:")
print(
    results.head(20).to_string(index=False)
)

print("\nRisk Level Distribution:")
print(
    results["risk_level"].value_counts()
)

print("\nDecision Distribution:")
print(
    results["decision"].value_counts()
)

# Save results
results.to_csv(
    "data/processed/risk_scores.csv",
    index=False
)

print("\nRisk scoring completed!")

print("\nSaved to:")
print("data/processed/risk_scores.csv")
