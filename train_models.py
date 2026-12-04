import json
import os

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42


def train_churn():
    df = pd.read_csv("data/processed/subscribers_clean.csv")
    leak = {"subscriber_id", "next_cycle_recharge_inr", "closure_request_logged", "churned"}
    features = [c for c in df.columns if c not in leak]
    X, y = df[features], df["churned"].astype(int)
    cat = [c for c in features if is_object_dtype(df[c].dtype) or is_string_dtype(df[c].dtype)]
    num = [c for c in features if c not in cat]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    model = Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    repeat_predictions = []
    for train_idx, test_idx in cv.split(X, y):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        repeat_predictions.append(
            pd.Series(fold_model.predict_proba(X.iloc[test_idx])[:, 1], index=test_idx)
        )
    probs_series = pd.concat(repeat_predictions).groupby(level=0).mean()
    probs = probs_series.sort_index().to_numpy()
    auc = roc_auc_score(y.loc[probs_series.sort_index().index], probs)
    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/churn_logistic.joblib")

    costs = [(threshold, int(np.sum((probs >= threshold) & (y == 0))),
              int(np.sum((probs < threshold) & (y == 1))))
             for threshold in np.arange(0.05, 0.96, 0.05)]
    threshold = min(costs, key=lambda row: 5 * row[1] + 20 * row[2])[0]
    full_prob = model.predict_proba(X)[:, 1]
    df["churn_probability"] = full_prob
    df["risk_band"] = pd.cut(
        df["churn_probability"], [-np.inf, 0.30, 0.60, np.inf],
        labels=["Low", "Medium", "High"], include_lowest=True
    ).astype(str)
    df["alert"] = np.where(df["churn_probability"] >= threshold, "Alert", "No Alert")
    df.to_csv("data/processed/subscriber_scores.csv", index=False)
    return {"cv_auc": auc, "threshold": threshold, "churn_rate": float(y.mean())}


def train_spend_and_segments():
    df = pd.read_csv("data/processed/subscriber_scores.csv")
    recharges = pd.read_csv("data/processed/recharges_clean.csv")
    failed = (
        recharges.assign(is_failed=recharges["status"].eq("failed").astype(int))
        .groupby("subscriber_id", as_index=False)["is_failed"].sum()
        .rename(columns={"is_failed": "n_failed_recharges_6m"})
    )
    df = df.merge(failed, on="subscriber_id", how="left")
    df["n_failed_recharges_6m"] = df["n_failed_recharges_6m"].fillna(0).astype(int)
    retained = df[df["next_cycle_recharge_inr"].notna()].copy()
    y = retained["next_cycle_recharge_inr"]
    features = ["monthly_recharge_inr", "tenure_months", "add_on_count",
                "hours_watched_per_week", "hd_hours_per_week",
                "sports_hours_per_week", "channels_watched", "support_calls_90d"]
    X = retained[features]
    model = LinearRegression().fit(X, y)
    retained["predicted_next_cycle_recharge_inr"] = model.predict(X)
    joblib.dump(model, "models/spend_linear.joblib")

    from sklearn.cluster import KMeans
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    segment_features = X[["monthly_recharge_inr", "hours_watched_per_week",
                          "tenure_months", "support_calls_90d"]]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(segment_features)
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=SEED)
    retained["segment"] = kmeans.fit_predict(scaled).astype(int)
    joblib.dump((scaler, kmeans), "models/segments_kmeans.joblib")

    mae = mean_absolute_error(y, retained["predicted_next_cycle_recharge_inr"])
    rmse = float(np.sqrt(mean_squared_error(y, retained["predicted_next_cycle_recharge_inr"])))
    retained["revenue_at_risk_inr"] = (
        retained["churn_probability"] * retained["predicted_next_cycle_recharge_inr"]
    )
    retained = retained.sort_values(
        ["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]
    )
    retained.to_csv("data/processed/revenue_at_risk.csv", index=False)
    return {"mae": mae, "rmse": rmse, "retained_count": len(retained)}


def run():
    churn = train_churn()
    spend = train_spend_and_segments()
    result = {"churn": churn, "spend": spend}
    with open("data/processed/model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("churn_metrics=" + json.dumps(churn))
    print("spend_metrics=" + json.dumps(spend))


if __name__ == "__main__":
    run()
