from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "medical_insurance.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1   # bump when training changes, so old saved models are rebuilt

TARGET = "charges"
INPUTS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC = ["age", "bmi", "children", "smoker_bmi"]
CATEGORICAL = ["sex", "smoker", "region", "age_group", "bmi_category"]

SEX = ["female", "male"]
REGION = ["northeast", "northwest", "southeast", "southwest"]


def load_data(path=DATA_PATH):
    """The CSV contains every record twice over; keep the 1,337 unique records."""
    return pd.read_csv(path).drop_duplicates().reset_index(drop=True)


def add_features(X):
    """Same engineered features as the notebook: age group, BMI category and smoker x BMI."""
    X = X.copy()
    X["age_group"] = pd.cut(X["age"], bins=[17, 30, 45, 60, 100],
                            labels=["Young", "Adult", "Middle_Age", "Senior"]).astype(str)
    X["bmi_category"] = pd.cut(X["bmi"], bins=[0, 18.5, 25, 30, 100],
                               labels=["Underweight", "Normal", "Overweight", "Obese"]).astype(str)
    X["smoker_bmi"] = X["bmi"] * (X["smoker"] == "yes").astype(int)
    return X


def build_model(estimator):
    """Feature engineering and preprocessing live inside the pipeline, so raw inputs go straight in."""
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(add_features)), ("preprocessor", prep),
                     ("model", estimator)])


def predict_charges(model, person):
    return float(model.predict(pd.DataFrame([person])[INPUTS])[0])
