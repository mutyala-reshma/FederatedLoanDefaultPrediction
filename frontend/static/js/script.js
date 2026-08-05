async function predictLoan() {

    // Read values
    const data = {
        Age: Number(document.getElementById("Age").value),
        Income: Number(document.getElementById("Income").value),
        LoanAmount: Number(document.getElementById("LoanAmount").value),
        CreditScore: Number(document.getElementById("CreditScore").value),
        YearsExperience: Number(document.getElementById("YearsExperience").value),
        Gender: document.getElementById("Gender").value,
        Education: document.getElementById("Education").value,
        City: document.getElementById("City").value,
        EmploymentType: document.getElementById("EmploymentType").value
    };

    // ---------- Validation ----------
    for (const key in data) {

        if (data[key] === "" || Number.isNaN(data[key])) {

            alert("Please fill all fields.");

            return;
        }
    }

    if (data.Age < 18 || data.Age > 100) {

        alert("Age should be between 18 and 100.");

        return;
    }

    if (data.CreditScore < 300 || data.CreditScore > 850) {

        alert("Credit Score should be between 300 and 850.");

        return;
    }

    // ---------- Loading ----------
    const prediction = document.getElementById("prediction");

    prediction.innerHTML =
        "<span class='spinner-border text-primary'></span> Predicting...";

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(data)

        });

        const result = await response.json();

        if (result.error) {

            alert(result.error);

            prediction.innerHTML = "Error";

            return;
        }

        // ---------------- Prediction ----------------

        prediction.innerHTML = result.prediction;

        prediction.className = "fw-bold";

        if (result.prediction === "Default") {

            prediction.classList.add("text-danger");

        } else {

            prediction.classList.add("text-success");

        }

        // ---------------- Confidence ----------------

        document.getElementById("confidence").innerHTML =
            result.confidence + "%";

        const confidenceBar =
            document.getElementById("confidenceBar");

        confidenceBar.style.width =
            result.confidence + "%";

        confidenceBar.innerHTML =
            result.confidence + "%";

        // ---------------- Probability ----------------

        document.getElementById("probability").innerHTML =
            result.default_probability + "%";

        const probabilityBar =
            document.getElementById("probabilityBar");

        probabilityBar.style.width =
            result.default_probability + "%";

        probabilityBar.innerHTML =
            result.default_probability + "%";

        // ---------------- Risk Badge ----------------

        const risk =
            document.getElementById("risk");

        risk.innerHTML =
            result.risk_level;

        risk.className =
            "badge fs-6";

        if (result.risk_level === "Low") {

            risk.classList.add("bg-success");

        }

        else if (result.risk_level === "Medium") {

            risk.classList.add("bg-warning", "text-dark");

        }

        else {

            risk.classList.add("bg-danger");

        }

    }

    catch (error) {

        console.error(error);

        prediction.innerHTML = "Server Error";

        alert("Unable to connect to the server.");

    }

}

// Reset button support
document.addEventListener("DOMContentLoaded", () => {

    const resetButton = document.querySelector("button[type='reset']");

    if (!resetButton) return;

    resetButton.addEventListener("click", () => {

        document.querySelectorAll("input").forEach(input => input.value = "");

        document.querySelectorAll("select").forEach(select => select.selectedIndex = 0);

        document.getElementById("prediction").innerHTML = "Waiting...";
        document.getElementById("prediction").className = "fw-bold";

        document.getElementById("confidence").innerHTML = "--";
        document.getElementById("probability").innerHTML = "--";

        document.getElementById("confidenceBar").style.width = "0%";
        document.getElementById("confidenceBar").innerHTML = "0%";

        document.getElementById("probabilityBar").style.width = "0%";
        document.getElementById("probabilityBar").innerHTML = "0%";

        const risk = document.getElementById("risk");
        risk.innerHTML = "--";
        risk.className = "badge bg-secondary fs-6";
    });

});