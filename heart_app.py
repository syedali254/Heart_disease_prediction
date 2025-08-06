import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# ---- Train and cache model ----
@st.cache_resource
def load_and_train():
    df = pd.read_csv("heart.csv")
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, y , test_size=0.2, random_state=42, stratify=y)


    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=2,
        min_samples_split=4,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, Y_train)

    from sklearn.model_selection import cross_val_score
    accuracy = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy').mean()

    return model, scaler, accuracy, list(X.columns), X_scaled, y

# Load everything
model, scaler, accuracy, feature_names, X_scaled, y = load_and_train()

# ---- Page config ----
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("❤️ Heart Disease Prediction App")
st.markdown("Enter patient details below to predict heart disease risk using a trained machine learning model.")
st.markdown(f"**Model Accuracy (CV Avg):** `{accuracy * 100:.2f}%`")

# ---- Input form ----
with st.form("predict_form"):
    st.subheader("🔍 Patient Information")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 55)
        sex = st.radio("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        trestbps = st.number_input("Resting BP (mm Hg)", 80, 200, 130)
        chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 250)
        fbs = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.selectbox("Resting ECG", [0, 1, 2])

    with col2:
        thalach = st.number_input("Max Heart Rate", 60, 220, 160)
        exang = st.radio("Exercise Induced Angina", [0, 1])
        oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.2, step=0.1)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Major Vessels Colored (ca)", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia", [0, 1, 2, 3])

    submitted = st.form_submit_button("🔍 Predict")

    if submitted:
        input_dict = {
            'age': [age], 'sex': [sex], 'cp': [cp], 'trestbps': [trestbps], 'chol': [chol],
            'fbs': [fbs], 'restecg': [restecg], 'thalach': [thalach], 'exang': [exang],
            'oldpeak': [oldpeak], 'slope': [slope], 'ca': [ca], 'thal': [thal]
        }

        input_df = pd.DataFrame(input_dict)
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]
        confidence = proba[prediction]

        st.subheader("🩺 Prediction Result")

        if prediction == 1:
            st.error("⚠️ The patient is **likely to have heart disease**.")
        else:
            st.success("✅ The patient is **unlikely to have heart disease**.")

        st.markdown(f"**Confidence:** `{confidence:.2f}`")
        st.progress(int(confidence * 100))

        # Show both class probabilities
        st.markdown("### 🔬 Prediction Probabilities")
        st.info(f"**No Heart Disease (Class 0):** `{proba[0]:.2f}`")
        st.info(f"**Has Heart Disease (Class 1):** `{proba[1]:.2f}`")

        # Optional interpretation
        st.markdown("### 🧠 Risk Interpretation")
        if confidence < 0.60:
            st.warning("🔎 Model is not very confident. Recommend further tests.")
        elif confidence < 0.85:
            st.info("🔹 Medium risk. Consider lifestyle changes or follow-up.")
        else:
            st.success("✅ High confidence in prediction.")

        st.markdown("---")
        st.caption("Model trained on [UCI Heart Disease dataset](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)")

# ---- Feature correlation heatmap ----
with st.expander("📊 Feature Correlation Heatmap"):
    df = pd.read_csv("heart.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ---- Confusion Matrix and Classification Report ----
