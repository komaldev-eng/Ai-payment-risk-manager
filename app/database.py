import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "risk_manager.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL NOT NULL,
            fraud_probability REAL NOT NULL,
            risk_score REAL NOT NULL,
            risk_level TEXT NOT NULL,
            decision TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_transaction(amount, fraud_probability, risk_score,
                     risk_level, decision):

    conn = get_connection()

    conn.execute("""
        INSERT INTO transactions
        (amount, fraud_probability, risk_score, risk_level, decision)
        VALUES (?, ?, ?, ?, ?)
    """, (
        amount,
        fraud_probability,
        risk_score,
        risk_level,
        decision
    ))

    conn.commit()
    conn.close()


def get_transactions():

    conn = get_connection()

    cursor = conn.execute("""
        SELECT
            id,
            amount,
            fraud_probability,
            risk_score,
            risk_level,
            decision,
            created_at
        FROM transactions
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return rows