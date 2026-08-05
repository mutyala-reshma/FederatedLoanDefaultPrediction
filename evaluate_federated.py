import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from federated.server import server

# -----------------------------
# Create results folder
# -----------------------------
os.makedirs("results", exist_ok=True)

# -----------------------------
# Load global test dataset
# -----------------------------
data = pd.read_csv("dataset/global_test.csv")

X = data.drop("LoanApproved", axis=1)
y = data["LoanApproved"]

# -----------------------------
# Federated Prediction
# -----------------------------
predictions, probabilities = server.predict(X)

# -----------------------------
# Metrics
# -----------------------------
accuracy = accuracy_score(y, predictions)
precision = precision_score(y, predictions)
recall = recall_score(y, predictions)
f1 = f1_score(y, predictions)
roc_auc = roc_auc_score(y, probabilities[:, 1])

print("=" * 50)
print("Federated Ensemble Evaluation")
print("=" * 50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC AUC  : {roc_auc:.4f}")

cm = confusion_matrix(y, predictions)

print("\nConfusion Matrix")
print(cm)

report = classification_report(y, predictions)

print("\nClassification Report")
print(report)

# =========================================================
# 1. Confusion Matrix
# =========================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

disp.plot(cmap="Blues")
plt.title("Federated Ensemble - Confusion Matrix")
plt.savefig("results/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 2. ROC Curve
# =========================================================

RocCurveDisplay.from_predictions(
    y,
    probabilities[:, 1]
)

plt.title(f"ROC Curve (AUC={roc_auc:.3f})")
plt.savefig("results/roc_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 3. Precision Recall Curve
# =========================================================

PrecisionRecallDisplay.from_predictions(
    y,
    probabilities[:, 1]
)

plt.title("Precision Recall Curve")
plt.savefig("results/precision_recall_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 4. Metrics Bar Chart
# =========================================================

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc
}

plt.figure(figsize=(8,5))
plt.bar(metrics.keys(), metrics.values())
plt.ylim(0,1)
plt.ylabel("Score")
plt.title("Federated Ensemble Performance")
plt.savefig("results/metrics_bar_chart.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 5. Class Distribution
# =========================================================

counts = y.value_counts()

plt.figure(figsize=(6,4))
plt.bar(
    ["No Default","Default"],
    counts.values
)

plt.title("Class Distribution")
plt.ylabel("Number of Samples")
plt.savefig("results/class_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 6. Feature Importance (Random Forest)
# =========================================================

rf = joblib.load("models/client2_model.pkl")

importance = rf.feature_importances_

indices = np.argsort(importance)

plt.figure(figsize=(8,6))
plt.barh(
    X.columns[indices],
    importance[indices]
)

plt.title("Random Forest Feature Importance")
plt.savefig(
    "results/feature_importance_client2.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =========================================================
# 7. Feature Importance (XGBoost)
# =========================================================

xgb = joblib.load("models/client3_model.pkl")

importance = xgb.feature_importances_

indices = np.argsort(importance)

plt.figure(figsize=(8,6))
plt.barh(
    X.columns[indices],
    importance[indices]
)

plt.title("XGBoost Feature Importance")
plt.savefig(
    "results/feature_importance_client3.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# =========================================================
# 8. Save Text Report
# =========================================================

with open("results/evaluation_report.txt", "w") as f:

    f.write("Federated Ensemble Evaluation\n")
    f.write("="*40 + "\n\n")

    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n")
    f.write(f"ROC AUC  : {roc_auc:.4f}\n\n")

    f.write("Confusion Matrix\n")
    f.write(str(cm))

    f.write("\n\nClassification Report\n")
    f.write(report)

print("\nAll evaluation graphs saved inside the 'results' folder.")
