import joblib
import pandas as pd

def load_model():
    return joblib.load("models/churn_model.pkl")

def predict(model, input_data, columns):
    df = pd.DataFrame([input_data], columns=columns)
    prediction = model.predict(df)
    return "Churn" if prediction[0] == 1 else "Not Churn"
