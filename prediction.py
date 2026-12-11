
import joblib
import pandas as pd

# Load trained machine learning model
model = joblib.load("breast_cancer_model.pkl")

# Load feature names
df = pd.read_csv("dataset/breast_cancer_data.csv")
feature_names = df.drop("diagnosis", axis=1).columns

print("===================================")
print("     BREAST CANCER PREDICTION")
print("===================================")

print("\nEnter the 30 tumour measurements.")

# Collect input values
values = []

for feature in feature_names:
    value = float(input(f"Enter {feature}: "))
    values.append(value)

# Convert input into DataFrame
input_data = pd.DataFrame(
    [values],
    columns=feature_names
)

# Make prediction
prediction = model.predict(input_data)[0]

probabilities = model.predict_proba(input_data)[0]

print("\n========== PREDICTION RESULT ==========")

if prediction == 0:
    print("Prediction: MALIGNANT")
else:
    print("Prediction: BENIGN")

print("\nEducational model probability estimates:")
print("Malignant:", round(probabilities[0] * 100, 2), "%")
print("Benign:", round(probabilities[1] * 100, 2), "%")

print("\nPrediction completed!")
print("This is an educational demonstration,")
print("not a medical diagnosis.")
