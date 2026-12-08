import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score,r2_score,mean_squared_error
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

path=r"C:\Users\LARK\Downloads\04 Restaurant Sales.xlsx"
data=pd.read_excel(path, sheet_name="Restaurant Sales")
# print(data.head())



# xls=pd.ExcelFile(path)
# print(xls.sheet_names)

# for sheet in xls.sheet_names:
#     print("\n-----SHEET:", sheet,"-----")
#     data=pd.read_excel(path, sheet_name=sheet, header=None,nrows=10)
#     print(data)
print("shape:",data.shape)
print(data.head())
print(data.info())

# cleaning the data
data=data.dropna()
# ID has no predictive value
data=data.drop(columns=["Transaction ID"])

# feature engineering from date
data['Order Date']=pd.to_datetime(data['Order Date'])
data['Month']=data['Order Date'].dt.month
data['DayOfWeek']=data['Order Date'].dt.dayofweek
data=data.drop(columns=['Order Date'])


# split
X=data.drop(columns=['Customer Rating', 'Order Total'])
y=data['Order Total']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print(f"Train:{X_train.shape}, Test:{X_test.shape}")


# preprocessing stage
categorical=['Restaurant Location','Order Type','Menu Item','Category']
numeric=['Quantity','Unit Price','Month','DayOfWeek']


preprocessor=ColumnTransformer([
    ('cat',OneHotEncoder(handle_unknown='ignore'),categorical),
    ('num',StandardScaler(),numeric)
])

# train 2 models and comapre
models= {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }

for name,model in models.items():
    pipe=Pipeline([('prep',preprocessor),('model',model)])
    pipe.fit(X_train,y_train)
    pred=pipe.predict(X_test)
    print(f"\n{name}:")
    print("R2 Score:", round(r2_score(y_test,pred),4))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test,pred)),2))
    


    
    
        
    # predict a new order
    new_order=pd.DataFrame([{
        'Restaurant Location': 'Midtown East',
        'Order Type': 'Dine-in',
        'Menu Item': 'Craft Beer',
        'Category': 'Main',
        'Quantity': 2,
        'Unit Price': 7.99,
        'Month': 7,
        'DayOfWeek':5

    }])

# using the best model for prediction(RandomForest)
best_pipe=Pipeline([('prep', preprocessor),('model',RandomForestRegressor(n_estimators=100, random_state=42))])
best_pipe.fit(X_train,y_train)
print("\nPrediction for new order",best_pipe.predict(new_order))

import joblib
joblib.dump(best_pipe,'restaurant_model.pkl')
print('Model saved as restaurant_model.pkl')
