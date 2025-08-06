_****# ❤️ Heart Disease Prediction App

A machine learning web application that predicts the likelihood of heart disease based on clinical data. Built using **Random Forest Classifier**, **Streamlit**, and **Scikit-learn**.


---

## 🩺 Project Overview

This app takes clinical inputs from a patient and predicts whether the patient is likely to have heart disease. It is built on the **UCI Heart Disease Dataset** and trained using a highly accurate **Random Forest model** (Cross-Validation Accuracy ~99%).

### 🎯 Features
- Predicts heart disease using 13 clinical features
- Clean, interactive UI using Streamlit
- Live model accuracy and performance metrics
- Heatmap & classification report visualization
- Confidence percentage with every prediction

---

## 📊 Dataset

- Source: [UCI Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)
- Samples: 1,025 entries
- Target: Presence (`1`) or absence (`0`) of heart disease



## 🧠 Model Details

- Model: `RandomForestClassifier`
- Preprocessing: `StandardScaler` used to scale features
- CV Accuracy: `~99.02%`
- Hyperparameters:
  - `n_estimators=400`
  - `max_depth=10`
  - `min_samples_leaf=2`
  - `min_samples_split=4`
  - `class_weight='balanced'`

---

## 🖥️ Run Locally

### 🔧 Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/syedali254/Heart_disease_prediction.git
cd Heart_disease_prediction
pip install -r requirements.txt
********___
