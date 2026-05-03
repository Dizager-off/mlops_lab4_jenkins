import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = "data/insurance_processed.csv"
MODEL_DIR = "models"
BEST_MODEL_DIR = "best_model_mlflow"
EXPERIMENT_NAME = "jenkins_insurance_regression"

os.makedirs(MODEL_DIR, exist_ok=True)


def eval_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return rmse, mae, r2


def train_and_log(model_name, model, params, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        rmse, mae, r2 = eval_metrics(y_test, predictions)

        mlflow.log_param("model_name", model_name)

        for key, value in params.items():
            mlflow.log_param(key, value)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(model, name="model")

        model_path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

        print("Model:", model_name)
        print("RMSE:", rmse)
        print("MAE:", mae)
        print("R2:", r2)
        print("-" * 40)

        return {
            "model_name": model_name,
            "model": model,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        }


if __name__ == "__main__":
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["charges"])
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42
    )

    models = [
        (
            "LinearRegression",
            LinearRegression(),
            {}
        ),
        (
            "Ridge",
            Ridge(alpha=1.0),
            {"alpha": 1.0}
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=5,
                random_state=42
            ),
            {
                "n_estimators": 100,
                "max_depth": 5
            }
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            ),
            {
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 3
            }
        ),
    ]

    results = []

    for model_name, model, params in models:
        result = train_and_log(
            model_name,
            model,
            params,
            X_train,
            X_test,
            y_train,
            y_test
        )
        results.append(result)

    best_result = sorted(results, key=lambda x: x["r2"], reverse=True)[0]

    print("Best model:", best_result["model_name"])
    print("Best R2:", best_result["r2"])

    if os.path.exists(BEST_MODEL_DIR):
        import shutil
        shutil.rmtree(BEST_MODEL_DIR)

    mlflow.sklearn.save_model(
        sk_model=best_result["model"],
        path=BEST_MODEL_DIR
    )

    best_model_path = os.path.abspath(BEST_MODEL_DIR)

    with open("best_model.txt", "w") as f:
        f.write(best_model_path)

    print("Best model path:", best_model_path)