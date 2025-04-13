import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor
import joblib

df = pd.read_csv("pipeline_data.csv")

y = df["completion_time_left"]
x = df.drop(columns=["completion_time_left"])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(x_train, y_train)
lr_preds = lr.predict(x_test)

# XGBoost
xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
xgb.fit(x_train, y_train)
xgb_preds = xgb.predict(x_test)

def eval_model(y_true, y_pred, model_name):
    print(f"Evaluation metrics for {model_name}:")
    print(f"Mean Absolute Error: {mean_absolute_error(y_true, y_pred)}")
    print(f"Mean Squared Error: {mean_squared_error(y_true, y_pred)}")
    print(f"R^2 Score: {r2_score(y_true, y_pred)}")

eval_model(y_test, lr_preds, "Linear Regression")
eval_model(y_test, xgb_preds, "XGBoost")

joblib.dump(lr, "linear_model.joblib")
joblib.dump(xgb, "xgboost_model.joblib")
