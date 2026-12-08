import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,confusion_matrix,roc_auc_score
from sklearn.pipeline import Pipeline


path=r"C:\Users\LARK\Downloads\archive (28)\synthetic_customer_behavior_and_churn.csv"
data=pd.read_csv(path)
print(data.head())
print(data.info)
print(data.shape)

data=data.drop(columns=data.select_dtypes(include='object').columns)
print(data.head())

X=data.drop(columns=['churn'])
y=data['churn']


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)

model=RandomForestClassifier(class_weight='balanced',n_estimators=100,random_state=42)
model.fit(X_train,y_train)

y_pred=model.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)

print(f'Model accuracy:{accuracy *100:.2f}%')
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))


print(data.columns.tolist())
print("Total rows:",len(data))

importances=pd.Series(model.feature_importances_,index=X.columns)
print(importances.sort_values(ascending=False))

y_proba=model.predict_proba(X_test)[:, 1]
print('ROC AUC:', roc_auc_score(y_test,y_proba))