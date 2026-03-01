import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ---------------- LOAD DATA ----------------

data = pd.read_csv("qpv_dataset.csv")

# ---------------- FEATURES & LABEL ----------------

X = data[[
    "QBER",
    "Avg_Delay",
    "Delay_Deviation",
    "Detection_Rate",
    "Noise_Probability",
    "Loss_Probability"
]]

y = data["Label"]

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- TRAIN MODEL ----------------

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------

y_pred = model.predict(X_test)
print("\nModel Evaluation:")
print(classification_report(y_test, y_pred))

# ---------------- SAVE MODEL ----------------

with open("ml/qpv_ml_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel retrained and saved successfully!")