# model.py
import joblib
from sklearn.linear_model import LinearRegression
import pandas as pd
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_FILE = "model.pkl"

def train_model():
    data = pd.read_csv("Height_weight.csv")
    X = data.iloc[:,:1].values
    y = data.iloc[:,1].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"MSE: {mean_squared_error(y_test, y_pred)}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred)}")
    print(f"r2 score: {r2_score(y_test, y_pred)}")

    joblib.dump(model, MODEL_FILE)
    return model

def load_model():
    if os.path.exists(MODEL_FILE):
        try:
            model = joblib.load(MODEL_FILE)
            print("Model loaded from file")
            return model
        except:
            print("Error loading model, training new one")
            return train_model()
    else:
        print("No model found, training new one")
        return train_model()

if __name__ == "__main__":
    train_model()

