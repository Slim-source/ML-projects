import pandas as pd
import numpy as np
import joblib
import streamlit as st
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



st.title("Department Predictor")
st.write("Enter a new team member's age ane we will guess their department")

data=pd.DataFrame({
    'Department': ['ICT','HR','ICT','ACCOUNTING','ACCOUNTING','HR','ICT','ACCOUNTING','ICT','HR','ACCOUNTING','ACCOUNTING','ICT'],
    'age':[23,34,20,27,27,23,24,25,22,35,29,30,20]
})

X=data[['age']]
y=data['Department']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=99)


preprocessor=ColumnTransformer([
('num', StandardScaler(),['age'])
])

model=Pipeline([
    ('prep',preprocessor),
    ('model',RandomForestClassifier())
])

model.fit(X_train,y_train)

# input on the web page
age=st.number_input("Enter age of new member",min_value=18, max_value=60,value=21)


# predict button
if st.button("Predict Department"):
    new_member=pd.DataFrame({'age': [age]})
    prediction=model.predict(new_member)[0]
    st.success(f"Predicted Department:  **{prediction}**")


    # show possibilities tooo
    proba=model.predict_proba(new_member)[0]
    st.write('Probabilities')
    st.write(pd.DataFrame({
        'Department': model.named_steps['model'].classes_,
        'Probabilty': proba
    }))