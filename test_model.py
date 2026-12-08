
import joblib
import pandas as pd

artifact = joblib.load("credit_fraud_model.pkl")

model = artifact["model"]
threshold = artifact["threshold"]

print("Model loaded successfully!")
print("Model:", artifact["model_name"])
print("Threshold:", threshold)

sample = pd.DataFrame([{
    "Time": 406,
    "V1": -2.31,
    "V2": 1.95,
    "V3": -1.60,
    "V4": 3.99,
    "V5": -0.52,
    "V6": -1.42,
    "V7": -2.53,
    "V8": 1.39,
    "V9": -2.77,
    "V10": -2.77,
    "V11": 3.20,
    "V12": -2.89,
    "V13": -0.59,
    "V14": -4.29,
    "V15": 0.39,
    "V16": -1.14,
    "V17": -2.83,
    "V18": -0.02,
    "V19": 0.42,
    "V20": 0.13,
    "V21": 0.51,
    "V22": -0.01,
    "V23": -0.31,
    "V24": 0.07,
    "V25": 0.13,
    "V26": 0.07,
    "V27": 0.05,
    "V28": -0.15,
    "Amount": 0
}])

probability = model.predict_proba(sample)[0][1]
prediction = int(probability >= threshold)

print("\nFraud Probability:", round(probability * 100, 2), "%")
print("Prediction:", "Fraud" if prediction == 1 else "Legitimate")
