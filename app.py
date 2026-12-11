
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🎗️",
    layout="wide"
)

# Load model and dataset
model = joblib.load("breast_cancer_model.pkl")
df = pd.read_csv("dataset/breast_cancer_data.csv")

# Application title
st.title("🎗️ Breast Cancer Detection")
st.subheader("Machine Learning Based Prediction System")

st.write(
    "This application demonstrates breast cancer classification "
    "using a machine learning model."
)

st.warning(
    "Educational demonstration only. This application is not "
    "intended for medical diagnosis or treatment decisions."
)

# Dataset information
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", len(df))

with col2:
    st.metric("Total Features", len(df.columns) - 1)

with col3:
    st.metric("ML Model", "Logistic Regression")

# Sample selection
st.header("Test the Prediction Model")

sample_number = st.slider(
    "Select a dataset sample",
    min_value=0,
    max_value=len(df) - 1,
    value=0
)

# Get selected sample
sample = df.drop("diagnosis", axis=1).iloc[[sample_number]]

if st.button("Predict Result", type="primary"):

    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]

    malignant_index = list(model.classes_).index(0)
    benign_index = list(model.classes_).index(1)

    malignant_probability = probabilities[malignant_index] * 100
    benign_probability = probabilities[benign_index] * 100

    st.header("Prediction Result")

    if prediction == 0:
        st.error("Model Prediction: MALIGNANT")
    else:
        st.success("Model Prediction: BENIGN")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Malignant Probability",
            f"{malignant_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Benign Probability",
            f"{benign_probability:.2f}%"
        )

    st.caption(
        "These are model probability estimates, not clinical "
        "risk estimates or a medical diagnosis."
    )


# Diagnosis Distribution Chart
st.header("Diagnosis Distribution")

diagnosis_counts = (
    df["diagnosis"]
    .map({0: "Malignant", 1: "Benign"})
    .value_counts()
)

st.bar_chart(diagnosis_counts)

st.subheader("Dataset Preview")
st.dataframe(df.head(10))


# Machine Learning Model Comparison
st.header("Machine Learning Model Comparison")

comparison_df = pd.read_csv("model_comparison_results.csv")

st.subheader("Model Accuracy Comparison")

st.bar_chart(
    comparison_df,
    x="Model",
    y="Accuracy"
)

st.subheader("Malignant Recall Comparison")

st.bar_chart(
    comparison_df,
    x="Model",
    y="Malignant Recall"
)

st.subheader("Model Comparison Results")
st.dataframe(comparison_df, use_container_width=True)


# Exploratory Data Analysis
st.header("Exploratory Data Analysis")

st.subheader("Diagnosis Distribution")
st.image(
    "diagnosis_distribution.png",
    caption="Distribution of Benign and Malignant Cases",
    use_container_width=True
)

st.subheader("Feature Correlation Heatmap")
st.image(
    "correlation_heatmap.png",
    caption="Correlation Between Dataset Features",
    use_container_width=True
)


# Download Reports
st.header("Download Project Data")

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        label="Download Breast Cancer Dataset",
        data=df.to_csv(index=False),
        file_name="breast_cancer_dataset.csv",
        mime="text/csv"
    )

with col2:
    st.download_button(
        label="Download Model Comparison",
        data=comparison_df.to_csv(index=False),
        file_name="model_comparison_results.csv",
        mime="text/csv"
    )


# Footer
st.divider()
st.write("Breast Cancer Detection using Machine Learning")
st.caption("Educational project | Python | Scikit-learn | Streamlit")
