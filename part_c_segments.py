"""Part C: segments, spend model and revenue at risk. Run after part_b_churn.py:  python part_c_segments.py
Reads data/clean/subscribers.csv and outputs/test_scores.csv; writes outputs/segments.csv and outputs/retention_priority.csv."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
subs = pd.read_csv("data/clean/subscribers.csv")
SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

# Build the customer segments.
scaler = StandardScaler().fit(subs[SEG_COLS])
Xs = scaler.transform(subs[SEG_COLS])
print("== 1. K-means (K, inertia, silhouette) ==")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    print(f"K={k}: inertia={km.inertia_:.1f} silhouette={silhouette_score(Xs, km.labels_):.3f}")

K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Xs)
subs["segment_id"] = kmeans.labels_

# Describe and name each segment.
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
                                      hours=("hours_watched_per_week", "mean"), recharge=("monthly_recharge_inr", "mean"),
                                      churn=("churned", "mean"))
at_risk, premium = prof["churn"].idxmax(), prof["recharge"].idxmax()
rest = [s for s in prof.index if s not in (at_risk, premium)]
rest_sorted = sorted(rest, key=lambda s: prof.loc[s, "hours"], reverse=True)
NAMES = {at_risk: "At-Risk Newcomers", premium: "Premium Binge Loyalists",
         rest_sorted[0]: "Engaged Family Core", rest_sorted[1]: "Budget Steady"}
ACTIONS = {"At-Risk Newcomers": "onboarding calls, auto-renew setup, first-year loyalty offer",
           "Premium Binge Loyalists": "protect with priority support and early access; no discounts needed",
           "Engaged Family Core": "upsell HD and add-on packs",
           "Budget Steady": "keep price-stable; offer low-cost add-ons"}
subs["segment_name"] = subs["segment_id"].map(NAMES)
prof["name"] = prof.index.map(NAMES)
prof["action"] = prof["name"].map(ACTIONS)
print(f"\n== 2. Profile for K={K} (cluster numbers are only labels, with no order) ==")
print(prof.round(2).to_string())
print(f"Premium = cluster {premium}, At-Risk = cluster {at_risk}")

new = pd.DataFrame([[4, 15, 520]], columns=SEG_COLS)
z = scaler.transform(new)
dist = np.linalg.norm(kmeans.cluster_centers_ - z, axis=1)
print("\nnew subscriber (tenure 4, 15 h/week, INR 520): scaled =", z.round(3).tolist())
for s, d in enumerate(dist):
    print(f"  distance to centroid {s} ({NAMES[s]}): {d:.3f}")
print("hand nearest:", int(np.argmin(dist)), "| kmeans.predict:", int(kmeans.predict(z)[0]),
      "| agree:", int(np.argmin(dist)) == int(kmeans.predict(z)[0]))
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("outputs/segments.csv rows:", len(subs))

# Check feature correlations and fit the spend model.
print("\n== 3a. Correlations ==")
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print(corr.round(3).to_string())
for i in range(len(VIEW)):
    for j in range(i + 1, len(VIEW)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  |r|>0.9: {VIEW[i]} - {VIEW[j]}: {corr.iloc[i, j]:.3f}")

FEATS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
kept = subs[subs["churned"] == 0]
X_tr, X_te, y_tr, y_te = train_test_split(kept[FEATS], kept["next_cycle_recharge_inr"], test_size=0.2, random_state=SEED)
print(f"\n== 3b. Spend model: {len(X_tr)} train / {len(X_te)} test (retained subscribers only) ==")
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
fitted = {"linear": Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(X_tr, y_tr)}
cvr2 = {"linear": GridSearchCV(fitted["linear"], {}, cv=5, scoring="r2").fit(X_tr, y_tr).best_score_}
for name, est in [("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))]:
    g = GridSearchCV(Pipeline([("s", StandardScaler()), ("m", est)]), {"m__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_tr, y_tr)
    fitted[name], cvr2[name] = g.best_estimator_, g.best_score_
    print(f"{name}: best alpha={g.best_params_['m__alpha']}")
for name, m in fitted.items():
    p = m.predict(X_te)
    print(f"{name}: CV R2={cvr2[name]:.4f} | test R2={r2_score(y_te, p):.4f} MAE={mean_absolute_error(y_te, p):.2f} "
          f"RMSE={np.sqrt(mean_squared_error(y_te, p)):.2f}")

print("\n== 3c. Lasso coefficients ==")
lc = pd.Series(fitted["lasso"].named_steps["m"].coef_, index=FEATS)
print(lc.round(3).to_string())
print("exactly zero:", lc[lc == 0].index.tolist())

print("\n== 3d. Stability: coefficient of hours_watched_per_week over five 80% subsamples ==")
ci = FEATS.index("hours_watched_per_week")
for name, est in [("linear regression", LinearRegression()), ("ridge alpha=30", Ridge(alpha=30))]:
    cs = []
    for k in range(5):
        sub = X_tr.sample(frac=0.8, random_state=k)
        m = Pipeline([("s", StandardScaler()), ("m", est)]).fit(sub, y_tr.loc[sub.index])
        cs.append(m.named_steps["m"].coef_[ci])
    print(f"{name}: std ddof=0: {np.std(cs):.2f} | ddof=1: {np.std(cs, ddof=1):.2f}")

# Rank subscribers by estimated revenue at risk.
test = pd.read_csv("outputs/test_scores.csv").merge(subs[["subscriber_id", "segment_name"] + FEATS], on="subscriber_id")
test["predicted_next_recharge_inr"] = fitted["ridge"].predict(test[FEATS])
test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
top = test.sort_values(["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]).head(15)
cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
top[cols].to_csv("outputs/retention_priority.csv", index=False)
print("\n== 4. Revenue at risk (test subscribers) ==")
print(top[cols].round(2).to_string(index=False))
print(f"sum of revenue at risk (top 15): INR {top['revenue_at_risk_inr'].sum():,.2f} | actually churned: {int(top['churned'].sum())} of 15")