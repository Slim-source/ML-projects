import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler



path=r"C:\Users\LARK\Downloads\archive (7)\portland_housing.csv"
data=pd.read_csv(path)
# print(data.info)
# print(data.head())
print(data.dtypes)
print("Shape:",data.shape)
print("Nulls:",data.isnull().sum())
print("Duplicates:",data.duplicated().sum())

print(data.info)



# for numeric columns-use median
num_imputer=SimpleImputer(strategy="median")
# for categorical columns-use most frequent
cat_imputer=SimpleImputer(strategy="most_frequent")

print(len(data))
print(data.isnull().sum() /len(data)*100)

threshold=0.5
cols_to_drop=data.columns[data.isnull().mean()> threshold]
print("Dropping:", list(cols_to_drop))
data=data.drop(columns=cols_to_drop)

X=data.drop(columns=['bedrooms','zestimate','price'])
y=data['price']



X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

num_cols=X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols=X.select_dtypes(include=['object','category']).columns.tolist()

cat_cols=[c for c in cat_cols if X[c].nunique() <20]
print("kept cat_cols:",cat_cols)

X_train[cat_cols]=X_train[cat_cols].astype(str)
X_test[cat_cols]=X_test[cat_cols].astype(str)


# for which columns are min
# for cols in  cat_cols:
#     types=X[cols].dropna().apply(type).unique()
#     if len(types)> 1:
#         print("Problem Column:",cols,"has types:",types)
#         print(X[cols].unique()[:10])


# # force all cat columns to string
# for col in cat_cols:
#     X[col]=X[col].apply(lambda v: str(v) if pd.notna(v) else np.nan)


# auto preprocessor
preprocessor=ColumnTransformer([
    ('num',Pipeline([
        ('imputer',SimpleImputer(strategy='median')),
        ('scaler',StandardScaler())
    
    ]),num_cols),
    ('cat',Pipeline([
        ('imputer',SimpleImputer(strategy='most_frequent')),
        ('encoder',OneHotEncoder(handle_unknown='ignore'))
    ]), cat_cols)
])

# model
model=Pipeline([
    ('prep',preprocessor),
    ('model', RandomForestRegressor(n_estimators=100))
])

model.fit(X_train,y_train)
print("R2 score:",model.score(X_test,y_test))
