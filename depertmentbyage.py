import joblib
import pandas as pd

model=joblib.load('Depertmentby_age_pkl')

new_member=pd.DataFrame({'age': [37]})
predicted_department=model.predict(new_member)
print('Department :',predicted_department[0])