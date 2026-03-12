"""
Session 04 – Step 3: Training
Trains a Random Forest classifier and logs to MLflow.
"""

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
import joblib

def train(train_prepro):
    mlflow.set_tracking_uri("sqlite:///../mlflow.db")
    mlflow.set_experiment("Streamlit-Pipeline")

    X_train = train_prepro.drop("Transported", axis = 1)
    y_train = train_prepro["Transported"]

    with mlflow.start_run() as run:
        model = LogisticRegression(max_iter=200, C=0.316735)
        model.fit(X_train, y_train)

        mlflow.log_param("max_iter", 366)
        mlflow.log_param("C", 0.316735)
        mlflow.sklearn.log_model(sk_model=model, name="model_logreg", registered_model_name="Space_titan")
        joblib.dump(model, "artifacts/model_logreg.pkl")
        print(f"Model trained. Run ID: {run.info.run_id}")
        return run.info.run_id


if __name__ == "__main__":
    train(None)
