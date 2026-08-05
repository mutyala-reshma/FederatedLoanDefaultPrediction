import joblib
import pandas as pd
from federated.server import server

# ------------------------
# Load Encoders
# ------------------------

gender_encoder = joblib.load("models/encoders/Gender_encoder.pkl")
education_encoder = joblib.load("models/encoders/Education_encoder.pkl")
city_encoder = joblib.load("models/encoders/City_encoder.pkl")
employment_encoder = joblib.load("models/encoders/EmploymentType_encoder.pkl")


def predict_loan(data):

    # Encode categorical values
    data["Gender"] = gender_encoder.transform([data["Gender"]])[0]

    data["Education"] = education_encoder.transform(
        [data["Education"]]
    )[0]

    data["City"] = city_encoder.transform(
        [data["City"]]
    )[0]

    data["EmploymentType"] = employment_encoder.transform(
        [data["EmploymentType"]]
    )[0]

    # Create dataframe
    df = pd.DataFrame([data])

    # Ensure correct feature order
    df = df[
        [
            "Age",
            "Income",
            "LoanAmount",
            "CreditScore",
            "YearsExperience",
            "Gender",
            "Education",
            "City",
            "EmploymentType",
        ]
    ]

    prediction, probability = server.predict(df)

    default_probability = float(probability[0][1])

    confidence = max(probability[0])

    if default_probability < 0.30:
        risk = "Low"

    elif default_probability < 0.70:
        risk = "Medium"

    else:
        risk = "High"

    return {
        "prediction": (
            "Default"
            if prediction[0] == 1
            else "No Default"
        ),
        "default_probability": round(
            default_probability * 100,
            2,
            ),
        "confidence": round(
            confidence * 100,
            2,
            ),
        "risk_level": risk,
    }

