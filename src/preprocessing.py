import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

DATA_PATH = Path("data/raw/creditcard.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

print("=" * 60)
print("PAYMENT RISK MANAGER - PREPROCESSING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\n Original dataset shape")
print(df.shape)

# --------------------------------------------------
# 3. Check Missing Values
# --------------------------------------------------


print("\nMissing Value")
print(df.isnull().sum().sum())

# --------------------------------------------------
# 4. Remove Exact Duplicates
# --------------------------------------------------

duplicate_count = df.duplicated().sum()

print("\nDuplicate rows:", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Shape after removing duplicates:")
print(df.shape)

# --------------------------------------------------
# 5. Separate Features and Target
# --------------------------------------------------

X = df.drop(columns=["Class"])

y = df["Class"]


print("\nFeature shape:")
print(X.shape)

print("\nTarget distribution:")
print(y.value_counts())


print("\nTarget percentage:")
print(
    (y.value_counts(normalize=True) * 100).round(4)
)


# --------------------------------------------------
# 6. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

print("\nTraining data:")
print(X_train.shape)

print("\nTesting data:")
print(X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 7. Scale Time and Amount
# --------------------------------------------------

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# --------------------------------------------------
# 8. Save Processed Data
# --------------------------------------------------

X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)


# --------------------------------------------------
# 9. Save Scaler
# --------------------------------------------------

import joblib

joblib.dump(
    scaler,
    OUTPUT_DIR / "scaler.pkl"
)


# --------------------------------------------------
# 10. Final Summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)

print("\nFiles saved:")

print("data/processed/X_train.csv")
print("data/processed/X_test.csv")
print("data/processed/y_train.csv")
print("data/processed/y_test.csv")
print("data/processed/scaler.pkl")
