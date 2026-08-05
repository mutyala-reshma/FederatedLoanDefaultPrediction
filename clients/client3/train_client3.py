import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# Load client data
data = pd.read_csv("clients/client3/client3_data.csv")

# Features and target
X = data.drop("LoanApproved", axis=1)
y = data["LoanApproved"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train XGBoost
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Client 3 Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(
    model,
    "models/client3_model.pkl"
)

print("Client 3 Model Saved Successfully!")