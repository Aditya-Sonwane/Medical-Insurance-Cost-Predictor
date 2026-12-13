import json
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

from src.model import INPUTS, METRICS_PATH, MODEL_PATH, MODEL_VERSION, TARGET, build_model, load_data

SEED = 42
# The same search spaces as the notebook
DT_GRID = {"model__max_depth": [3, 5, 10, None], "model__min_samples_split": [2, 5, 10],
           "model__min_samples_leaf": [1, 2, 4]}
RF_GRID = {"model__n_estimators": [100, 200], "model__max_depth": [5, 10, None],
           "model__min_samples_split": [2, 5], "model__min_samples_leaf": [1, 2]}


def scores(y, p):
    return {"r2": float(r2_score(y, p)), "mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p)))}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[INPUTS], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    scoring = {"mse": "neg_mean_squared_error", "r2": "r2"}

    candidates = {
        "Predict the average": (build_model(DummyRegressor()), None),
        "Linear regression": (build_model(LinearRegression()), None),
        "Decision tree (tuned)": (build_model(DecisionTreeRegressor(random_state=SEED)), DT_GRID),
        "Random forest (tuned)": (build_model(RandomForestRegressor(random_state=SEED)), RF_GRID),
    }
    comparison, fitted = {}, {}
    for name, (pipe, grid) in candidates.items():
        if grid:
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
            pipe, params = gs.best_estimator_, {k.split("__")[1]: v for k, v in gs.best_params_.items()}
        else:
            params = None
        r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, return_train_score=True)
        comparison[name] = {"cv_rmse": float(np.sqrt(-r["test_mse"].mean())), "cv_r2": float(r["test_r2"].mean()),
                            "train_r2": float(r["train_r2"].mean()), "params": params}
        fitted[name] = pipe.fit(X_tr, y_tr)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in comparison[name].items()})

    # The winner is picked on cross-validation, so the test set stays untouched until the end
    best = min((n for n in comparison if n != "Predict the average"), key=lambda n: comparison[n]["cv_rmse"])
    test = {"train": scores(y_tr, fitted[best].predict(X_tr)), "test": scores(y_te, fitted[best].predict(X_te))}
    print("selected", best, test)

    final = build_model(fitted[best].named_steps["model"].__class__(**fitted[best].named_steps["model"].get_params()))
    # Errors are much larger for smokers, so the typical error shown in the app is given per group
    oof = cross_val_predict(final, X, y, cv=cv)
    mae_by_smoker = {g: float(mean_absolute_error(y[X["smoker"] == g], oof[(X["smoker"] == g).to_numpy()]))
                     for g in ("no", "yes")}
    print("typical error by smoker (cross-validated)", mae_by_smoker)
    final.fit(X, y)   # refit on all unique records for the app
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "selected": best, "comparison": comparison, "test": test,
        "rows": len(df), "test_rows": len(X_te), "mae_by_smoker": mae_by_smoker,
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
                          for c in ["age", "bmi", "children"]}}, indent=2))


if __name__ == "__main__":
    main()
