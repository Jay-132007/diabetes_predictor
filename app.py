import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split ,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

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

X = df.drop(['Outcome'], axis=1) # input : exclude outcome rest all will be input
y = df['Outcome'] # output

# train test split
X_train,X_test,y_train,y_test= train_test_split(
    X,y,
    test_size=0.2,
    random_state=5
)


# hyperparameter tuning :

# param_dist = {
#     'n_estimators': [520,530,550,575,600],
#     'max_depth': [ 30,35,40,45,50],
#     'min_samples_split': [12,15,17],
#     'min_samples_leaf': [1, 2, 3],
#     'max_features': ['sqrt', 'log2', None],
#     'criterion': ['gini', 'entropy'],
    
# }

# rf = RandomForestClassifier(
#     random_state=42,
#     n_jobs=-1
# )

# random_search = RandomizedSearchCV(
#     estimator=rf,
#     param_distributions=param_dist,
#     n_iter=30,
#     cv=5,
#     scoring='recall',
#     # random_state=42,
#     n_jobs=-1
# )

# random_search.fit(X_train, y_train)

# model = random_search.best_estimator_
# print("Best Parameters:")
# print(random_search.best_params_)

# print("Best CV Score:")
# print(random_search.best_score_)

# model

model=RandomForestClassifier(
    n_estimators=600,
    random_state=5,
    min_samples_split=15,
    min_samples_leaf=1,
    criterion="entropy",
    max_depth=35
)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

print("Test Accuracy:", accuracy * 100, "%")
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(y_test, y_pred))
# evaluation 

#  Model prediction on test data
# y_pred = model.predict(X_test)

# # Evaluation metrics
# accuracy = accuracy_score(y_test, y_pred)
# cm = confusion_matrix(y_test, y_pred)

# report = classification_report(
#     y_test,
#     y_pred,
#     output_dict=True
# )

# UI

import streamlit as st

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# TITLE

st.title("🩺 Diabetes Prediction System")
st.write("Machine Learning based diabetes risk prediction system.")

st.divider()

# MODEL PERFORMANCE

st.header("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        "Precision",
        f"{report['1']['precision'] * 100:.2f}%"
    )

with col3:
    st.metric(
        "Recall",
        f"{report['1']['recall'] * 100:.2f}%"
    )

with col4:
    st.metric(
        "F1 Score",
        f"{report['1']['f1-score'] * 100:.2f}%"
    )


# Confusion Matrix
st.subheader("🔲 Confusion Matrix")
st.dataframe(
    cm,
    use_container_width=True
)

st.divider()

# PATIENT INPUTS


st.header("👤 Patient Information")
st.write("Enter the patient's details below.")

preg = st.number_input(
    "🤰 Pregnancies",
    min_value=0,
    max_value=20,
    value=0,
    help="Number of times the patient has been pregnant"
)

glucose = st.number_input(
    "🩸 Glucose Level",
    min_value=0,
    max_value=300,
    value=120,
    help="Blood glucose level"
)

bp = st.number_input(
    "💓 Blood Pressure",
    min_value=0,
    max_value=200,
    value=70,
    help="Blood pressure in mmHg"
)

bmi = st.number_input(
    "⚖️ BMI",
    min_value=0.0,
    max_value=60.0,
    value=25.0,
    help="Body Mass Index"
)

age = st.number_input(
    "🎂 Age",
    min_value=1,
    max_value=100,
    value=25
)



# PREDICTION


st.divider()

if st.button(
    "🔍 Predict Diabetes",
    use_container_width=True
):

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


    
    # RESULT
    

    st.header("🔮 Prediction Result")

    if prediction[0] == 1:

        st.error(
            "⚠️ High Risk of Diabetes"
        )
        st.warning("⚠️ Please consult a healthcare professional for further evaluation.")

    else:

        st.success(
            "✅ Low Risk of Diabetes"
        )
        st.balloons()