import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score


path=r"C:\Users\LARK\Downloads\student_sleep_screen_time_academic_performance.csv"

data=pd.read_csv(path)
print(data)
print(data.isnull().sum())
print(data.dtypes)


cols_to_fill=['energy_level','concentration_difficulty','cgpa']
data[cols_to_fill]=data[cols_to_fill].fillna(data[cols_to_fill].mean())


data=data.drop(columns=['residence_type','major_category','chronotype','gender','student_id','age','semester_type','year_of_study','caffeine_drinks_per_day','avg_bedtime_hour','weekend_sleep_delta_hours','concentration_difficulty','exercise_days_per_week'])

print(data.isnull().sum())
print(data.dtypes)

X=data.drop(columns=['cgpa'])
y=data['cgpa']


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)


categorical=['primary_device','device_free_before_bed','has_part_time_job']
numerical=['avg_sleep_hours_weekday','pre_sleep_screen_time_min','naps_per_week','sleep_quality_score','energy_level','weekly_study_hours','class_attendance_percent']

preprocessor=ColumnTransformer([
    ('cat',OneHotEncoder(handle_unknown='ignore'), categorical),
    # ('cat',LabelEncoder(),categorical),
    ('num','passthrough', numerical)

])

model=Pipeline([('prep',preprocessor),('model', RandomForestRegressor(n_estimators=100,random_state=42))])
model.fit(X_train,y_train)
y_pred=model.predict(X_test)

print('Train Score',X_train,y_train)
print('Test Score',X_test,y_test)

R2score=r2_score(y_test,y_pred)
print("\nR2 Score:",R2score)


import joblib
joblib.dump(model,'yangu_model.pkl')
print("\nModel saved successfuly")





