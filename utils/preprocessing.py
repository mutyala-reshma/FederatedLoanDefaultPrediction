import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("dataset/loan_risk_prediction_dataset.csv")

print("Original Shape:", data.shape)

# -----------------------------
# Handle Missing Values
# -----------------------------

# Numerical columns → fill with median
data["Income"] = data["Income"].fillna(data["Income"].median())
data["CreditScore"] = data["CreditScore"].fillna(data["CreditScore"].median())

# Categorical column → fill with mode
data["Education"] = data["Education"].fillna(data["Education"].mode()[0])

# -----------------------------
# Encode Categorical Features
# -----------------------------

encoder = LabelEncoder()

categorical_columns = [
    "Gender",
    "Education",
    "City",
    "EmploymentType"
]

for column in categorical_columns:
    data[column] = encoder.fit_transform(data[column])

# -----------------------------
# Features and Target
# -----------------------------

X = data.drop("LoanApproved", axis=1)
y = data["LoanApproved"]

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

print("\nPreprocessing Completed Successfully!")