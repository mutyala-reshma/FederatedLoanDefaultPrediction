import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import joblib
# Load dataset
data = pd.read_csv("dataset/loan_risk_prediction_dataset.csv")

# ----------------------------
# Handle missing values
# ----------------------------
data["Income"] = data["Income"].fillna(data["Income"].median())
data["CreditScore"] = data["CreditScore"].fillna(data["CreditScore"].median())
data["Education"] = data["Education"].fillna(data["Education"].mode()[0])

# ----------------------------
# Encode categorical features
# ----------------------------


categorical_columns = [
    "Gender",
    "Education",
    "City",
    "EmploymentType"
]

os.makedirs("models/encoders", exist_ok=True)

for col in categorical_columns:
    encoder = LabelEncoder()
    data[col] = encoder.fit_transform(data[col])

    joblib.dump(
        encoder,
        f"models/encoders/{col}_encoder.pkl"
    )
# ----------------------------
# Split into Train and Global Test
# ----------------------------
train_data, test_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["LoanApproved"]
)

# Save global test set
test_data.to_csv(
    "dataset/global_test.csv",
    index=False
)

# ----------------------------
# Split training data into 3 clients
# ----------------------------
client1, remaining = train_test_split(
    train_data,
    test_size=0.66,
    random_state=42,
    stratify=train_data["LoanApproved"]
)

client2, client3 = train_test_split(
    remaining,
    test_size=0.50,
    random_state=42,
    stratify=remaining["LoanApproved"]
)

# Save clients
client1.to_csv(
    "clients/client1/client1_data.csv",
    index=False
)

client2.to_csv(
    "clients/client2/client2_data.csv",
    index=False
)

client3.to_csv(
    "clients/client3/client3_data.csv",
    index=False
)

print("=" * 50)
print("Federated Data Split Completed")
print("=" * 50)

print("Client 1:", client1.shape)
print("Client 2:", client2.shape)
print("Client 3:", client3.shape)
print("Global Test:", test_data.shape)