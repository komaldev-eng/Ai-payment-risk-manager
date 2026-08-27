import pandas as pd
import joblib

MODEL_PATH = "models/random_forest.pkl"
DATA_PATH = "data/processed/X_test.csv"

model = joblib.load(MODEL_PATH)
X_test = pd.read_csv(DATA_PATH)

probabilities = model.predict_proba(X_test)[:, 1]

results = pd.DataFrame({
    "index": X_test.index,
    "fraud_probability": probabilities
})

# Find examples from each risk range
low = results[results["fraud_probability"] < 0.30]

medium = results[
    (results["fraud_probability"] >= 0.30) &
    (results["fraud_probability"] < 0.70)
]

high = results[results["fraud_probability"] >= 0.70]

print("\n==========================================")
print("RISK LEVEL ANALYSIS")
print("==========================================")

print(f"\nLOW transactions    : {len(low)}")
print(f"MEDIUM transactions : {len(medium)}")
print(f"HIGH transactions   : {len(high)}")

print("\n------------------------------------------")
print("SAMPLE LOW")
print("------------------------------------------")

print(low.sort_values("fraud_probability").head(3))

print("\n------------------------------------------")
print("SAMPLE MEDIUM")
print("------------------------------------------")

print(medium.sort_values("fraud_probability").head(3))

print("\n------------------------------------------")
print("SAMPLE HIGH")
print("------------------------------------------")

print(high.sort_values("fraud_probability", ascending=False).head(3))