const form = document.getElementById("predictionForm");

form.addEventListener("submit", async function (event) {

    event.preventDefault();

    const loading = document.getElementById("loading");
    const result = document.getElementById("result");

    // Show loading
    loading.classList.remove("hidden");

    try {

        // ==========================================
        // COLLECT TRANSACTION DATA
        // ==========================================

        const transaction = {};

        transaction.Time = Number(
            document.getElementById("Time").value
        );

        for (let i = 1; i <= 28; i++) {

            transaction[`V${i}`] = Number(
                document.getElementById(`V${i}`).value
            );

        }

        transaction.Amount = Number(
            document.getElementById("Amount").value
        );


        console.log("Sending transaction:", transaction);


        // ==========================================
        // SEND REQUEST TO FLASK
        // ==========================================

        const response = await fetch("/api/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(transaction)

        });


        const data = await response.json();

        console.log("API response:", data);


        // ==========================================
        // CHECK RESPONSE
        // ==========================================

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "Prediction failed"
            );

        }


        // ==========================================
        // GET PREDICTION
        // ==========================================

        const prediction = data.prediction;

        console.log("Prediction:", prediction);


        // ==========================================
        // DISPLAY FRAUD PROBABILITY
        // ==========================================

        const probability =
            Number(prediction.fraud_probability) * 100;

        document.getElementById("probability").textContent =
            probability.toFixed(2) + "%";


        // ==========================================
        // DISPLAY RISK SCORE
        // ==========================================

        document.getElementById("riskScore").textContent =
            Number(prediction.risk_score).toFixed(2);


        // ==========================================
        // DISPLAY RISK LEVEL
        // ==========================================

        document.getElementById("riskLevel").textContent =
            prediction.risk_level;


        // ==========================================
        // DISPLAY DECISION
        // ==========================================

        document.getElementById("decision").textContent =
            prediction.decision;
            await loadHistory();
            await loadStats();

        // ==========================================
        // UPDATE PROGRESS BAR
        // ==========================================

        const probabilityBar =
            document.getElementById("probabilityBar");

        if (probabilityBar) {

            probabilityBar.style.width =
                probability + "%";

        }


        // ==========================================
        // RISK COLOR
        // ==========================================

        const riskLevel =
            document.getElementById("riskLevel");

        const decision =
            document.getElementById("decision");


        // Remove previous classes
        riskLevel.classList.remove(
            "low",
            "medium",
            "high"
        );

        decision.classList.remove(
            "approve",
            "review",
            "block"
        );


        // Apply new classes
        if (prediction.risk_level === "LOW") {

            riskLevel.classList.add("low");

        }
        else if (prediction.risk_level === "MEDIUM") {

            riskLevel.classList.add("medium");

        }
        else if (prediction.risk_level === "HIGH") {

            riskLevel.classList.add("high");

        }


        if (prediction.decision === "APPROVE") {

            decision.classList.add("approve");

        }
        else if (prediction.decision === "REVIEW") {

            decision.classList.add("review");

        }
        else if (prediction.decision === "BLOCK") {

            decision.classList.add("block");

        }


        // ==========================================
        // SHOW RESULT
        // ==========================================

        result.classList.remove("hidden");


    } catch (error) {

        console.error("Prediction error:", error);

        alert(
            "Prediction failed: " + error.message
        );

    } finally {

        loading.classList.add("hidden");

    }

});

// ==========================================
// TRANSACTION HISTORY
// ==========================================

async function loadHistory() {

    try {

        const response = await fetch("/api/history");

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || "Unable to load history");
        }

        const historyBody =
            document.getElementById("historyBody");

        historyBody.innerHTML = "";

        if (data.transactions.length === 0) {

            historyBody.innerHTML = `
                <tr>
                    <td colspan="7">
                        No transactions yet.
                    </td>
                </tr>
            `;

            return;
        }


        data.transactions.forEach(transaction => {

            const row = document.createElement("tr");

            row.innerHTML = `
                <td>#${transaction.id}</td>

                <td>
                    ₹${Number(transaction.amount).toFixed(2)}
                </td>

                <td>
                    ${(Number(transaction.fraud_probability) * 100).toFixed(2)}%
                </td>

                <td>
                    ${Number(transaction.risk_score).toFixed(2)}
                </td>

                <td>
                    <span class="risk-badge ${transaction.risk_level.toLowerCase()}">
                        ${transaction.risk_level}
                    </span>
                </td>

                <td>
                    <span class="decision-badge ${transaction.decision.toLowerCase()}">
                        ${transaction.decision}
                    </span>
                </td>

                <td>
                    ${transaction.created_at}
                </td>
            `;

            historyBody.appendChild(row);

        });

    } catch (error) {

        console.error(
            "History error:",
            error
        );

    }

}



// ==========================================
// DASHBOARD STATISTICS
// ==========================================

async function loadStats() {

    try {

        const response = await fetch("/api/stats");

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || "Unable to load statistics");
        }

        const stats = data.stats;

        document.getElementById("totalTransactions")
            .textContent = stats.total_transactions;

        document.getElementById("fraudDetected")
            .textContent = stats.fraud_detected;

        document.getElementById("averageRisk")
            .textContent = stats.average_risk;

        document.getElementById("approvalRate")
            .textContent = stats.approval_rate + "%";

    } catch (error) {

        console.error(
            "Stats error:",
            error
        );

    }
}

// ==========================================
// EXPLAINABLE AI
// ==========================================

async function loadExplanation() {

    try {

        const response = await fetch("/api/explain");

        const data = await response.json();

        if (!data.success) {
            throw new Error(
                data.error || "Unable to load explanation"
            );
        }

        const container =
            document.getElementById("explanationList");

        container.innerHTML = "";

        data.features.forEach((item, index) => {

            const feature = document.createElement("div");

            feature.className = "explanation-item";

            feature.innerHTML = `
                <div class="explanation-top">

                    <span>
                        #${index + 1} ${item.feature}
                    </span>

                    <strong>
                        ${item.importance}%
                    </strong>

                </div>

                <div class="explanation-bar">

                    <div
                        class="explanation-progress"
                        style="width: ${item.importance}%">
                    </div>

                </div>
            `;

            container.appendChild(feature);

        });

    } catch (error) {

        console.error(
            "Explanation error:",
            error
        );

        document.getElementById(
            "explanationList"
        ).innerHTML = `
            <p>Unable to load AI explanation.</p>
        `;
    }
}

document.addEventListener("DOMContentLoaded", () => {
    loadHistory();
    loadStats();
    loadExplanation();
});

// ==========================================
// DEMO TRANSACTIONS
// ==========================================

const demoTransactions = {

    low: {
        Time: 50000,
        Amount: 500,
        V1: -1.2, V2: 0.8, V3: 1.1, V4: 2.5,
        V5: -0.5, V6: 0.3, V7: -1.2, V8: 0.2,
        V9: -0.8, V10: -2.1, V11: 1.5, V12: -2.0,
        V13: 0.4, V14: -2.5, V15: 0.2, V16: -1.1,
        V17: -2.2, V18: -0.5, V19: 0.3, V20: 0.1,
        V21: 0.2, V22: -0.1, V23: 0.05, V24: -0.2,
        V25: 0.1, V26: 0.05, V27: 0.1, V28: -0.05
    },

    medium: {
        Time: 75000,
        Amount: 2500,
        V1: -2.1, V2: 1.7, V3: -1.8, V4: 3.2,
        V5: -1.4, V6: 1.1, V7: -2.0, V8: 0.8,
        V9: -1.7, V10: -3.5, V11: 2.4, V12: -3.1,
        V13: 1.2, V14: -4.0, V15: 0.7, V16: -2.2,
        V17: -3.4, V18: -1.1, V19: 0.8, V20: 0.4,
        V21: 0.6, V22: -0.5, V23: 0.2, V24: -0.6,
        V25: 0.3, V26: 0.2, V27: 0.4, V28: -0.2
    },

    high: {
        Time: 85000,
        Amount: 12000,
        V1: -4.5, V2: 3.2, V3: -5.1, V4: 6.2,
        V5: -3.8, V6: 2.7, V7: -4.9, V8: 2.1,
        V9: -3.7, V10: -6.8, V11: 4.5, V12: -6.2,
        V13: 2.8, V14: -7.5, V15: 1.9, V16: -4.1,
        V17: -6.5, V18: -2.8, V19: 2.1, V20: 1.2,
        V21: 1.8, V22: -1.4, V23: 0.7, V24: -1.5,
        V25: 0.8, V26: 0.6, V27: 1.0, V28: -0.5
    }

};


function loadDemo(type) {

    const transaction = demoTransactions[type];

    Object.keys(transaction).forEach(key => {

        const input = document.getElementById(key);

        if (input) {
            input.value = transaction[key];
        }

    });

    // Open advanced features
    const advanced = document.querySelector(".advanced");

    if (advanced) {
        advanced.open = true;
    }

}