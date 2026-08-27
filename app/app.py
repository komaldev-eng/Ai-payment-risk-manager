from flask import Flask , render_template, request, jsonify
from database import init_db, save_transaction, get_transactions
import sys
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

from predictor import predict_transaction

app = Flask(__name__)


@app.route("/") 
def home():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        result = predict_transaction(data)

        # Save transaction
        save_transaction(
            amount=float(data["Amount"]),
            fraud_probability=float(result["fraud_probability"]),
            risk_score=float(result["risk_score"]),
            risk_level=result["risk_level"],
            decision=result["decision"]
        )

        return jsonify({
            "success": True,
            "prediction": result
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


@app.route("/api/history", methods=["GET"])
def history():

    try:
        rows = get_transactions()

        transactions = []

        for row in rows:
            transactions.append({
                "id": row[0],
                "amount": row[1],
                "fraud_probability": row[2],
                "risk_score": row[3],
                "risk_level": row[4],
                "decision": row[5],
                "created_at": row[6]
            })

        return jsonify({
            "success": True,
            "transactions": transactions
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/stats", methods=["GET"])
def stats():

    try:
        rows = get_transactions()

        total = len(rows)

        fraud_detected = sum(
            1 for row in rows
            if row[5] == "BLOCK"
        )

        average_risk = (
            sum(float(row[3]) for row in rows) / total
            if total > 0 else 0
        )

        approved = sum(
            1 for row in rows
            if row[5] == "APPROVE"
        )

        approval_rate = (
            (approved / total) * 100
            if total > 0 else 0
        )

        return jsonify({
            "success": True,
            "stats": {
                "total_transactions": total,
                "fraud_detected": fraud_detected,
                "average_risk": round(average_risk, 2),
                "approval_rate": round(approval_rate, 2)
            }
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500    


@app.route("/api/explain", methods=["GET"])
def explain():

    try:

        file_path = ROOT_DIR / "data" / "processed" / "feature_importance.csv"

        df = pd.read_csv(file_path, index_col=0)

        top_features = []

        for feature, row in df.head(5).iterrows():

            top_features.append({
                "feature": feature,
                "importance": round(
                    float(row["importance"]) * 100,
                    2
                )
            })

        return jsonify({
            "success": True,
            "features": top_features
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5001)



