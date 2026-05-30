Diabetes Prediction System
About the Project :

This project predicts whether a person is likely to have diabetes based on basic health information such as glucose level, blood pressure, BMI, age, and pregnancy count.

The project uses Machine Learning with a Random Forest Classifier and provides an interactive Streamlit interface where users can enter their details and get instant predictions.

Features:

Data Cleaning
Data Visualization using Matplotlib
Machine Learning Model Training
Diabetes Risk Prediction
Interactive Streamlit Web Application

Dataset Features:

The model uses the following inputs:

Pregnancies
Glucose
Blood Pressure
Skin Thickness
Insulin
BMI
Diabetes Pedigree Function
Age

Target:

Outcome (0 = Non-Diabetic, 1 = Diabetic)

Libraries Used:

Pandas
NumPy
Matplotlib
Scikit-learn
Streamlit

How It Works :

1. Load the diabetes dataset.
2. Clean and analyze the data.
3. Visualize important health factors.
4. Train a Random Forest model.
5. Take user input through Streamlit.
6. Predict diabetes risk.


Run the Project

Install required libraries:

pip install pandas numpy matplotlib scikit-learn streamlit

Run the application:

streamlit run app.py


Project Outcome :

The system predicts whether a patient has a high risk or low risk of diabetes based on the entered health information.

