import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

DATA_PATH = Path("data/raw/creditcard.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)


print("=" * 60)
print("PAYMENT RISK MANAGER - REAL DATASET EDA")
print("=" * 60)


# --------------------------------------------------
# 3. Basic Information
# --------------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())


# --------------------------------------------------
# 4. Data Types
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)

print(df.dtypes)


# --------------------------------------------------
# 5. Missing Values
# --------------------------------------------------

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing = df.isnull().sum()

print(missing)

print("\nTotal Missing Values:", missing.sum())


# --------------------------------------------------
# 6. Duplicate Rows
# --------------------------------------------------

print("\n" + "=" * 60)
print("DUPLICATES")
print("=" * 60)

duplicates = df.duplicated().sum()

print("Duplicate rows:", duplicates)


# --------------------------------------------------
# 7. Statistical Summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

print(df.describe())


# --------------------------------------------------
# 8. Class Distribution
# --------------------------------------------------

print("\n" + "=" * 60)
print("FRAUD DISTRIBUTION")
print("=" * 60)

class_counts = df["Class"].value_counts()

print(class_counts)

class_percentage = (
    df["Class"]
    .value_counts(normalize=True)
    * 100
)

print("\nPercentage:")
print(class_percentage.round(4))


# --------------------------------------------------
# 9. Fraud Distribution Plot
# --------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Class"
)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution.png"
)

plt.close()


# --------------------------------------------------
# 10. Transaction Amount Distribution
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50,
    kde=True
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "amount_distribution.png"
)

plt.close()


# --------------------------------------------------
# 11. Amount: Fraud vs Legitimate
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount"
)

plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Class")
plt.ylabel("Amount")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_vs_amount.png"
)

plt.close()


# --------------------------------------------------
# 12. Time Distribution
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Time",
    bins=50
)

plt.title("Transaction Time Distribution")
plt.xlabel("Time")
plt.ylabel("Number of Transactions")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "time_distribution.png"
)

plt.close()


# --------------------------------------------------
# 13. Fraud vs Time
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Time"
)

plt.title("Transaction Time: Fraud vs Legitimate")
plt.xlabel("Class")
plt.ylabel("Time")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fraud_vs_time.png"
)

plt.close()


# --------------------------------------------------
# 14. Correlation Analysis
# --------------------------------------------------

correlation = df.corr(numeric_only=True)

print("\n" + "=" * 60)
print("CORRELATION WITH FRAUD")
print("=" * 60)

print(
    correlation["Class"]
    .sort_values(ascending=False)
)


# --------------------------------------------------
# 15. Correlation Heatmap
# --------------------------------------------------

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "correlation_matrix.png"
)

plt.close()


# --------------------------------------------------
# 16. Fraud Feature Statistics
# --------------------------------------------------

print("\n" + "=" * 60)
print("FRAUD TRANSACTION STATISTICS")
print("=" * 60)

fraud_df = df[df["Class"] == 1]

normal_df = df[df["Class"] == 0]

print("\nAverage transaction amount:")

print(
    "Legitimate:",
    round(normal_df["Amount"].mean(), 2)
)

print(
    "Fraud:",
    round(fraud_df["Amount"].mean(), 2)
)


print("\nMedian transaction amount:")

print(
    "Legitimate:",
    round(normal_df["Amount"].median(), 2)
)

print(
    "Fraud:",
    round(fraud_df["Amount"].median(), 2)
)


# --------------------------------------------------
# 17. Top Features Correlated With Fraud
# --------------------------------------------------

correlation_with_class = (
    correlation["Class"]
    .drop("Class")
    .abs()
    .sort_values(ascending=False)
)

print("\nTop 10 features by absolute correlation:")

print(
    correlation_with_class.head(10)
)


# --------------------------------------------------
# 18. Save EDA Summary
# --------------------------------------------------

summary = pd.DataFrame({
    "metric": [
        "total_transactions",
        "legitimate_transactions",
        "fraud_transactions",
        "fraud_percentage",
        "missing_values",
        "duplicate_rows"
    ],

    "value": [
        len(df),
        int((df["Class"] == 0).sum()),
        int((df["Class"] == 1).sum()),
        round(df["Class"].mean() * 100, 4),
        int(df.isnull().sum().sum()),
        int(duplicates)
    ]
})


summary.to_csv(
    OUTPUT_DIR / "eda_summary.csv",
    index=False
)


# --------------------------------------------------
# DONE
# --------------------------------------------------

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nResults saved to:")
print(OUTPUT_DIR)