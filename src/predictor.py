import pandas as pd
import joblib


class PaymentRiskPredictor:

    def __init__(self):

        self.model = joblib.load(
            "models/random_forest.pkl"
        )

        self.feature_columns = pd.read_csv(
            "data/processed/X_train.csv",
            nrows=0
        ).columns.tolist()

    def predict(self, transaction):

        # Convert input to DataFrame
        df = pd.DataFrame([transaction])

        # Ensure correct feature order
        df = df[self.feature_columns]

        # Fraud probability
        probability = self.model.predict_proba(df)[0][1]

        # Risk score
        risk_score = probability * 100

        # Risk level and decision
        if risk_score < 30:

            risk_level = "LOW"
            decision = "APPROVE"

        elif risk_score < 70:

            risk_level = "MEDIUM"
            decision = "REVIEW"

        else:

            risk_level = "HIGH"
            decision = "BLOCK"

        return {
            "fraud_probability": round(
                probability, 4
            ),
            "risk_score": round(
                risk_score, 2
            ),
            "risk_level": risk_level,
            "decision": decision
        }
predictor = PaymentRiskPredictor()


def predict_transaction(transaction):
    return predictor.predict(transaction)


if __name__ == "__main__":

    predictor = PaymentRiskPredictor()

    transaction = {
        "Time": 50000,
        "V1": -1.2,
        "V2": 0.8,
        "V3": 1.1,
        "V4": 2.5,
        "V5": -0.5,
        "V6": 0.3,
        "V7": -1.2,
        "V8": 0.2,
        "V9": -0.8,
        "V10": -2.1,
        "V11": 1.5,
        "V12": -2.0,
        "V13": 0.4,
        "V14": -2.5,
        "V15": 0.2,
        "V16": -1.1,
        "V17": -2.2,
        "V18": -0.5,
        "V19": 0.3,
        "V20": 0.1,
        "V21": 0.2,
        "V22": -0.1,
        "V23": 0.05,
        "V24": -0.2,
        "V25": 0.1,
        "V26": 0.05,
        "V27": 0.1,
        "V28": -0.05,
        "Amount": 500.00
    }

    result = predictor.predict(transaction)

    print("\nPrediction:")
    print(result)