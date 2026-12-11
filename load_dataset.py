
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load the breast cancer dataset
data = load_breast_cancer()

# Convert dataset into a DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add target column
df["diagnosis"] = data.target

# Save dataset as CSV
df.to_csv("dataset/breast_cancer_data.csv", index=False)

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nDiagnosis Distribution:")
print(df["diagnosis"].value_counts())
