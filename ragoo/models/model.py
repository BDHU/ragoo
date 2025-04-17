import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import xgboost as xgb
import joblib

df = pd.read_csv(
    "expanded_pipeline_data.csv",
    dtype={
        "initial_query_length": "int",
        "max_intermediate_query_length": "int",
        "node_time": "float",
        "sum_time_so_far": "float",
        "min_nodes_remaining": "int",
        "max_nodes_remaining": "int",
        "time_left": "float",
    },
)

y = df["time_left"]
x = df.drop(columns=["time_left"])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.1, random_state=42
)


def eval_model(y_true, y_pred, model_name):
    print(f"Evaluation metrics for {model_name}:")
    print(f"Mean Absolute Error: {mean_absolute_error(y_true, y_pred)}")
    print(f"Mean Squared Error: {mean_squared_error(y_true, y_pred)}")
    print(f"R^2 Score: {r2_score(y_true, y_pred)}\n")


# XGBoost
use_gpu_for_training = True
if use_gpu_for_training:
    import cupy as cp

    xgb = XGBRegressor(tree_method="hist", device="cuda")
    xgb.fit(cp.array(x_train.values), cp.array(y_train.values))

    xgb_preds = xgb.predict(cp.array(x_test.values))
    xgb_preds = cp.asnumpy(xgb_preds)
    xgb = XGBRegressor(tree_method="hist")
    xgb.fit(x_train, y_train)

    xgb_preds = xgb.predict(x_test)
else:
    xgb = XGBRegressor(tree_method="hist")
    xgb.fit(x_train, y_train)
    xgb_preds = xgb.predict(x_test)


eval_model(y_test, xgb_preds, "XGBoost")
booster = xgb.get_booster()
booster.save_model("xgb_model.json")

# Linear Regression
linear_pipeline = Pipeline(
    [("scaler", StandardScaler()), ("linear", LinearRegression())]
)

linear_pipeline.fit(x_train, y_train)
lr_preds = linear_pipeline.predict(x_test)

eval_model(y_test, lr_preds, "Linear Regression")
joblib.dump(linear_pipeline, "linear_pipeline.joblib")
