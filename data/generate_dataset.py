import pandas as pd
import numpy as np

np.random.seed(42)

N = 10000

data = pd.DataFrame({
    "transaction_id": [f"TXN{i:06d}" for i in range(1, N + 1)],

    "amount": np.round(
        np.random.lognormal(mean=6, sigma=1, size=N),
        2
    ),

    "hour": np.random.randint(0, 24, N),

    "merchant_category": np.random.choice(
        ["Grocery", "Electronics", "Travel", "Food",
         "Fashion", "Entertainment", "Healthcare"],
        N
    ),

    "payment_method": np.random.choice(
        ["UPI", "Credit Card", "Debit Card", "Wallet", "Net Banking"],
        N
    ),

    "device_type": np.random.choice(
        ["Mobile", "Desktop", "Tablet"],
        N
    ),

    "location": np.random.choice(
        ["India", "USA", "UK", "Singapore", "UAE", "Canada"],
        N
    ),

    "is_international": np.random.choice(
        [0, 1],
        N,
        p=[0.85, 0.15]
    ),

    "failed_attempts": np.random.poisson(0.5, N),

    "account_age_days": np.random.randint(1, 2500, N),

    "transactions_last_24h": np.random.poisson(3, N),

    "avg_transaction_amount": np.round(
        np.random.lognormal(mean=5.5, sigma=0.7, size=N),
        2
    ),

    "device_changed": np.random.choice(
        [0, 1],
        N,
        p=[0.8, 0.2]
    ),

    "ip_risk_score": np.round(
        np.random.uniform(0, 100, N),
        2
    ),

    "velocity_score": np.round(
        np.random.uniform(0, 100, N),
        2
    )
})


# Calculate risk probability
# --------------------------------------------------
# Calculate transaction risk score
# --------------------------------------------------

risk_score = (
    0.015 * data["amount"]
    + 1.5 * data["failed_attempts"]
    + 0.8 * data["transactions_last_24h"]
    + 0.04 * data["ip_risk_score"]
    + 0.04 * data["velocity_score"]
    + 2.0 * data["device_changed"]
    + 2.5 * data["is_international"]
    + np.where(data["hour"].between(0, 5), 3, 0)
)

# Add random variation
risk_score += np.random.normal(0, 3, N)


# --------------------------------------------------
# Create approximately 8% fraud transactions
# --------------------------------------------------

FRAUD_RATE = 0.08

fraud_count = int(N * FRAUD_RATE)

# Transactions with highest risk become fraud
fraud_indices = np.argsort(risk_score)[-fraud_count:]

data["is_fraud"] = 0

data.loc[fraud_indices, "is_fraud"] = 1

# Save dataset
data.to_csv("data/transactions.csv", index=False)

print("Dataset generated successfully!")
print(f"Rows: {len(data)}")
print(f"Columns: {len(data.columns)}")
print("\nFraud distribution:")
print(data["is_fraud"].value_counts())

print("\nDataset saved to:")
print("data/transactions.csv")