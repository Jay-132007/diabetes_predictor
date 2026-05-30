import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

# loading data 
df = pd.read_csv("diabetes.csv")

# basic info about dataset
print(df.head())
print(df.shape)
print(df.info())

#checking null values 
print(df.isnull().sum())

# handling missing values if any :
df.dropna(inplace=True)

#visualization :
# diabetes distribution :
plt.figure(figsize=(10, 6))
outcome_counts = df['Outcome'].value_counts()

plt.bar(outcome_counts.index, outcome_counts.values)
plt.title("Diabetes Distribution")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.savefig("diabetes_distribution.png")
plt.show()

#age distribution :
plt.figure(figsize=(10, 6))
plt.hist(df['Age'], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("age_distribution.png")
plt.show()

#glucose distribution :
plt.figure(figsize=(10,6))
plt.hist(df['Glucose'], bins=20)
plt.title("Glucose Distribution")
plt.xlabel("Glucose")
plt.ylabel("Frequency")
plt.savefig("glucose_distribution.png")
plt.show()

#BMI distribution :
plt.figure(figsize=(10,6))
plt.hist(df['BMI'], bins=20)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.savefig("BMI_distribution.png")
plt.show()

# age vs glucose :
plt.figure(figsize=(10,6))
plt.scatter(df['Age'], df['Glucose'])
plt.title("Age vs Glucose")
plt.xlabel("Age")
plt.ylabel("Glucose")
plt.savefig("age_vs_glucose.png")
plt.show()

# diabetic vs non diabetic :
plt.figure(figsize=(10,6))
outcome_d = df['Outcome'].value_counts()

plt.pie(
    outcome_d.values,
    labels=['Non-Diabetic', 'Diabetic'],
    autopct='%1.1f%%'
)
plt.title("Diabetes Distribution")
plt.savefig("diabetic_vs_nondiabetic.png")
plt.show()

# prediction phase 

X = df.drop('Outcome', axis=1) # input : exclude outcome rest all will be input
y = df['Outcome'] # output

# train test split
X_train,X_test,y_train,y_test= train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)
# model
model=RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# UI

import streamlit as st

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")
st.write("Enter patient details below to predict diabetes risk.")

st.divider()

preg = st.number_input(
    "🤰 Pregnancies",
    min_value=0,
    max_value=20,
    help="Number of times the patient has been pregnant"
)

glucose = st.number_input(
    "🩸 Glucose Level",
    min_value=0,
    max_value=300,
    help="Blood sugar level"
)

bp = st.number_input(
    "💓 Blood Pressure",
    min_value=0,
    max_value=200,
    help="Blood pressure in mmHg"
)

bmi = st.number_input(
    "⚖️ BMI",
    min_value=0.0,
    max_value=60.0,
    help="Body Mass Index"
)

age = st.number_input(
    "🎂 Age",
    min_value=1,
    max_value=100
)

if st.button("🔍 Predict", use_container_width=True):

    patient = [[
        preg,
        glucose,
        bp,
        0,      # SkinThickness
        0,      # Insulin
        bmi,
        0,      # DiabetesPedigreeFunction
        age
    ]]

    prediction = model.predict(patient)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")
        st.balloons()