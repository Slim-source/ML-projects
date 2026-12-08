import pandas as pd
import numpy as np
import sklearn
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score,mean_squared_error


path=r"C:\Users\LARK\Downloads\Retail-Store-Transactions.xlsx"
xls=pd.ExcelFile(path)
print(xls.sheet_names)
data=pd.read_excel(path,sheet_name="Sheet1")
print(data.head())
print(data.info)
print('Shape:',data.shape)
print(data.isnull().sum())

data['Date']=pd.to_datetime(data['Date'])
data['Month']=data['Date'].dt.month



data=data.drop(columns=['Time','StoreID','TransactionID','Cashier','Date'])
print(data.head())



X=data.drop(columns=['TotalPrice'])
y=data['TotalPrice']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

categorical=['Location','Product','PaymentType','StoreManager','TimeOfDay','DayOfWeek']
numeric=['Quantity','UnitPrice','Month']

preprocessor= ColumnTransformer([
    ('cat',OneHotEncoder(handle_unknown='ignore'),categorical),
    ('num', 'passthrough', numeric)

])

model=Pipeline([('prep',preprocessor),('model', RandomForestRegressor(n_estimators=100))])
model.fit(X_train,y_train)

print("Encoding Worked")
print("Train Score:",model.score(X_train,y_train))
print("Test Score:", model.score(X_test,y_test))


# see what the encoded columns look like
encoded_names=model.named_steps['prep'].get_feature_names_out()
print(encoded_names)


new_sale=pd.DataFrame([{
    "Location": "Store C",
    "Product": "Tablet",
    "Quantity": 4,
    "UnitPrice": 364.22,
    "PaymentType":"Debit Card",
    "StoreManager": "Liam",
    "TimeOfDay": "Evening",
    "DayOfWeek": "Friday",
    "Month": 3


}])

predicted_total=model.predict(new_sale)
print("\nPredicted Total :",predicted_total)
print("Real price should be:", 4*364.22)


import joblib
joblib.dump(model,"practise_model.pkl")
print("Model saved as practise_model.pkl")