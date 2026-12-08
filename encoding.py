import sklearn
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier



data=pd.DataFrame({
    'Department': ['ICT','HR','ICT','ACCOUNTING','ACCOUNTING','HR','ICT','ACCOUNTING','ICT','HR','ACCOUNTING','ACCOUNTING','ICT'],
    'age':[23,34,20,27,27,23,24,25,22,35,29,30,20]
})
print(data)

X=data[['age']]
y=data['Department']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

preprocessor=ColumnTransformer([
    ('num',StandardScaler(), ['age'])
])
model=Pipeline([
('prep',preprocessor), 
('model',RandomForestClassifier())
])

model.fit(X_train,y_train)
print('The model score is:',model.score(X_test,y_test))
# print('encoded data:',model)

new_member=pd.DataFrame({'age': [31]})
predicted_department=model.predict(new_member)
print('Department :',predicted_department[0])

import joblib
joblib.dump(model,'Departmentby_age_pkl')
print('model saved successfuly')





