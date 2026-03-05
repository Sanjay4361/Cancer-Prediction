import streamlit as st
import pandas as pd
import pickle
from sklearn.compose import ColumnTransformer

st.image(r'https://innomatics.in/wp-content/uploads/2023/01/innomatics-footer-logo.png')
st.title("Cancer Prediction using Machine Learning")

df = pd.read_csv(r'cancer_prediction_data (2).csv')
df.dropna(inplace=True)

with open (r'model.pkl','rb') as file:
    Model = pickle.load(file)
    
AGE = st.number_input("Enter The Age",min_value=1,max_value=100)
GENDER = st.selectbox("Enter The Gender", df["Gender"].unique())
TUMOR_SIZE = st.number_input("Enter the Tumor size")
TUMOR_GRADE = st.selectbox("Enter the Tumor Grade",df['Tumor_Grade'].unique())
SYMPT_Severity = st.selectbox( "Enter Symptoms_Severity",df['Symptoms_Severity'].unique())
Family_History = st.selectbox("Enter Family_History",df['Family_History'].unique())
Smoking_History	= st.selectbox("Enter Smoking_History",df['Smoking_History'].unique())
Alcohol_Consumption = st.selectbox("Enter Alcohol_Consumption",df['Alcohol_Consumption'].unique())
Exercise_Frequency = st.selectbox("Enter Exercise_Frequency",df['Exercise_Frequency'].unique())

input_data = pd.DataFrame({'Age':[AGE], 'Gender':[GENDER], 'Tumor_Size':[TUMOR_SIZE], 'Tumor_Grade':[TUMOR_GRADE], 'Symptoms_Severity':[SYMPT_Severity],
       'Family_History':[Family_History], 'Smoking_History':[Smoking_History], 'Alcohol_Consumption':[Alcohol_Consumption],
       'Exercise_Frequency':[Exercise_Frequency],})


if st.button('Predict'):
    result =st.write(Model.predict(input_data))
    if result == 0:
        st.write('Cancer is not Diognised')
    else:
        st.write('Cancer is Diognised')
        
        