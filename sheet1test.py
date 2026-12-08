import joblib
import pandas as pd
model=joblib.load('practise_model.pkl')
new_sale=pd.DataFrame([{
    "Location":'Store C',
    "Product":'Monitor',
    "Quantity": 2,
    "UnitPrice": 80.73,
    "PaymentType": "Online",
    "StoreManager":"Noah",
    "TimeOfDay": "Afternoon",
    "DayOfWeek": "Monday",
    "Month": 7
}])

predicted_total=model.predict(new_sale)
print("\nPredicted Total:",predicted_total)
print("Actual Total Price:", 2*80.73)