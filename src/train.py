"""Train Linear Regression and Random Forest to predict Exam_Score."""
import os, json, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "StudentPerformanceFactors.csv")
MODELS = os.path.join(ROOT, "models")
REPORTS = os.path.join(ROOT, "reports")
os.makedirs(MODELS, exist_ok=True); os.makedirs(REPORTS, exist_ok=True)

TARGET = "Exam_Score"

def load_clean():
    df = pd.read_csv(DATA)
    # Drop rows missing target
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df

def build_pipeline(num_cols, cat_cols, k):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return pre

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    print(f"{name}: R2={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")
    return {"r2": r2, "mae": mae, "rmse": rmse}

def main():
    df = load_clean()
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    pre = build_pipeline(num_cols, cat_cols, k=15)

    pipelines = {
        "linear_regression": Pipeline([
            ("pre", pre),
            ("fs", SelectKBest(f_regression, k=15)),
            ("model", LinearRegression())
        ]),
        "random_forest": Pipeline([
            ("pre", pre),
            ("fs", SelectKBest(f_regression, k=15)),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
        ]),
    }

    metrics = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        metrics[name] = evaluate(name, pipe, X_test, y_test)
        joblib.dump(pipe, os.path.join(MODELS, f"{name}.joblib"))

    # Save schema for the frontend
    schema = {
        "target": TARGET,
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median())} for c in num_cols},
        "categorical": {c: sorted(X[c].dropna().unique().tolist()) for c in cat_cols},
    }
    with open(os.path.join(MODELS, "schema.json"), "w") as f:
        json.dump(schema, f, indent=2)
    with open(os.path.join(REPORTS, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved models + schema + metrics.")

if __name__ == "__main__":
    main()
