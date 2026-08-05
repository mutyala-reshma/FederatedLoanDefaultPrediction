import joblib
import numpy as np

# Load trained models
client1 = joblib.load("models/client1_model.pkl")
client2 = joblib.load("models/client2_model.pkl")
client3 = joblib.load("models/client3_model.pkl")

# Load scaler for Logistic Regression (Client 1)
try:
    scaler = joblib.load("models/client1_scaler.pkl")
except FileNotFoundError:
    scaler = None


class FederatedServer:

    def predict(self, X):

        # Client 1 (Logistic Regression)
        if scaler is not None:
            X_lr = scaler.transform(X)
        else:
            X_lr = X

        prob1 = client1.predict_proba(X_lr)

        # Client 2 (Random Forest)
        prob2 = client2.predict_proba(X)

        # Client 3 (XGBoost)
        prob3 = client3.predict_proba(X)

        # Average probabilities
        avg_prob = (prob1 + prob2 + prob3) / 3

        prediction = np.argmax(avg_prob, axis=1)

        return prediction, avg_prob


server = FederatedServer()