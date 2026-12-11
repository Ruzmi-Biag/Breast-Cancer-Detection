
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/breast_cancer_data.csv")

# Display dataset information
print("========== DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nStatistical Summary:")
print(df.describe())

# Diagnosis distribution
print("\n========== DIAGNOSIS COUNT ==========")
print(df["diagnosis"].value_counts())

# Diagnosis labels for visualization
df["diagnosis_label"] = df["diagnosis"].map({
    0: "Malignant",
    1: "Benign"
})

# Plot diagnosis distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="diagnosis_label")
plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Cases")
plt.savefig("diagnosis_distribution.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(14, 10))
correlation = df.drop(columns=["diagnosis_label"]).corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False
)

plt.title("Breast Cancer Feature Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

print("\nEDA completed successfully!")
print("Graphs saved successfully!")
