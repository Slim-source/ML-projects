import pandas as pd
import joblib


# load the saved model
model=joblib.load('restaurant_model.pkl')

new_order=pd.DataFrame([{
    'Restaurant Location':'Coral Gables',
    'Order Type': 'Delivery',
    'Menu Item': 'Chicken Parmesan',
    'Category': 'Main',
    'Quantity': 2,
    'Unit Price':18.99,
    'Month': 12,
    'DayOfWeek': 4
}])

print(model.predict(new_order))