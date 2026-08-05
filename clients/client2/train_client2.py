import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load client data
data = pd.read_csv("clients/client2/client2_data.csv")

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

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Client 2 Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(
    model,
    "models/client2_model.pkl"
)

print("Client 2 Model Saved Successfully!")