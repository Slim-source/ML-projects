import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix

path=r"C:\Users\LARK\Downloads\archive (26)\Bank Customer Churn Prediction.csv"
data=pd.read_csv(path)
print(data.head())
print(data.isnull().sum())
print('Duplicates:',data.duplicated().sum())

data=data.drop(columns=['customer_id','country','gender'])
print(data.head())

X=data.drop(columns=['churn'])
y=data['churn']


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)

model=RandomForestClassifier(class_weight='balanced',n_estimators=200, random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)
print(f'The model accuracy is:, { accuracy * 100:.2f}%')

print('Precison:',precision_score(y_test,y_pred))
print('Recall:',recall_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
# print(X.shape)
# print(y.shape)