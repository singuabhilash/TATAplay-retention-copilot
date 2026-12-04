"""Shared feature building for Part B (training) and copilot.py (re-scoring one subscriber).
n_success_6m, n_failed_6m and recency_days are not stored columns: they are computed from recharges as of 2026-03-31."""
import numpy as np
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]   # not known at prediction time


def recharge_features(recharges):
    """Return one row per subscriber that has recharge rows: n_success_6m, n_failed_6m, recency_days (as of SNAP)."""
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAP]
    g = r.groupby("subscriber_id")
    out = pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda s: int((s == "success").sum())),
        "n_failed_6m": g["status"].apply(lambda s: int((s == "failed").sum())),
    })
    last = r[r["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = (SNAP - last).dt.days          # NaN when there is no successful recharge
    return out.reset_index()


def build_feature_table(subscribers, recharges):
    """Join the three recharge features to subscribers. No recharge rows -> counts 0; recency stays missing."""
    df = subscribers.merge(recharge_features(recharges), on="subscriber_id", how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    df = df.replace({None: np.nan})
    return df