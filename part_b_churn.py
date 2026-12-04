"""Part B: churn prediction you can trust. Run: python part_b_churn.py
Order of use: TRAIN (fit preprocessing + models) -> VALIDATION (compare, tune, choose threshold and model) -> TEST (once, at the end)."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, NUMERIC, build_feature_table

SEED, COST_MISS, COST_OFFER = 42, 1200, 300
os.makedirs("outputs", exist_ok=True)


def make_prep(num, cat):
    """ColumnTransformer: median+scale for numeric, most-frequent+one-hot for categorical."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), cat)])


def pipe(clf, num=NUMERIC, cat=CATEGORICAL):
    """A Pipeline containing a fresh preprocessor, so every fit learns its statistics from the rows it is given."""
    return Pipeline([("prep", make_prep(num, cat)), ("clf", clf)])


def cost(y, pred):
    """INR cost: 1200 per missed churner + 300 per needless offer."""
    return int(COST_MISS * ((pred == 0) & (y == 1)).sum() + COST_OFFER * ((pred == 1) & (y == 0)).sum())


def scores(y, pred):
    """Accuracy, precision, recall and churn-class F1."""
    return dict(acc=accuracy_score(y, pred), prec=precision_score(y, pred, zero_division=0),
                rec=recall_score(y, pred), f1=f1_score(y, pred))


subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_feature_table(subs, rech)
y = df["churned"].astype(int)

print("== 1. Framing ==")
print(f"class balance: {int(y.sum())} of {len(y)} churned ({y.mean() * 100:.2f}%)")
print("recency_days missing:", int(df["recency_days"].isna().sum()))

# Split the data into training, validation, and test sets.
Xall = df[FEATURES + ["closure_request_logged", "next_cycle_recharge_inr"]]
X_tv, X_te, y_tv, y_te = train_test_split(Xall, y, test_size=0.2, stratify=y, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEED)
print("\n== 2. Split ==")
for n, a, b in [("train", X_tr, y_tr), ("validation", X_va, y_va), ("test", X_te, y_te)]:
    print(f"{n}: {len(a)} rows, {int(b.sum())} churners")

print("\nleakage experiment (RandomForest, validation set):")
leak = pipe(RandomForestClassifier(n_estimators=100, random_state=SEED),
            NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"])
leak.fit(X_tr, y_tr)
s = scores(y_va, leak.predict(X_va))
print(f"  WITH leakage columns:    acc={s['acc']:.3f} F1={s['f1']:.3f}")
clean_rf = pipe(RandomForestClassifier(n_estimators=100, random_state=SEED)).fit(X_tr, y_tr)
s = scores(y_va, clean_rf.predict(X_va))
print(f"  WITHOUT leakage columns: acc={s['acc']:.3f} F1={s['f1']:.3f}")

# from here on, leakage columns are never used
X_tr, X_va, X_te = X_tr[FEATURES], X_va[FEATURES], X_te[FEATURES]

# Fit preprocessing on the training data.
prep = make_prep(NUMERIC, CATEGORICAL).fit(X_tr)          # TRAIN rows only
Z = prep.transform(X_tr)
print("\n== 3. Preprocessing (fit on train only) ==")
print("output columns:", Z.shape[1], "| NaN left after transform:", int(np.isnan(Z.toarray() if hasattr(Z, "toarray") else Z).sum()))
print("learned median age:", prep.named_transformers_["num"].named_steps["impute"].statistics_[NUMERIC.index("age")])
print(f"scaler mean tenure: {prep.named_transformers_['num'].named_steps['scale'].mean_[0]:.2f} | full-data mean: {df['tenure_months'].mean():.2f}")

# Compare baseline and simple models.
print("\n== 4. Baseline and simple models (validation) ==")
base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
sb = scores(y_va, base.predict(X_va))
print(f"majority baseline: acc={sb['acc']:.3f} F1={sb['f1']:.3f}")
lr = pipe(LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
sl = scores(y_va, lr.predict(X_va))
print(f"logistic: acc={sl['acc']:.3f} prec={sl['prec']:.3f} rec={sl['rec']:.3f} F1={sl['f1']:.3f}")
for name, clf in [("decision tree", DecisionTreeClassifier(random_state=SEED)),
                  ("random forest", RandomForestClassifier(n_estimators=100, random_state=SEED))]:
    m = pipe(clf).fit(X_tr, y_tr)
    print(f"{name}: train acc={accuracy_score(y_tr, m.predict(X_tr)):.3f} val F1={f1_score(y_va, m.predict(X_va)):.3f}")
print("depth sweep (decision tree):  depth | train acc | val F1")
for d in range(1, 11):
    m = pipe(DecisionTreeClassifier(max_depth=d, random_state=SEED)).fit(X_tr, y_tr)
    print(f"  {d:>2} | {accuracy_score(y_tr, m.predict(X_tr)):.3f} | {f1_score(y_va, m.predict(X_va)):.3f}")

# Tune candidate models with cross-validation.
print("\n== 5. GridSearchCV (train rows only, scoring=f1) ==")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
gl = GridSearchCV(pipe(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv).fit(X_tr, y_tr)
gr = GridSearchCV(pipe(RandomForestClassifier(random_state=SEED)),
                  {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]},
                  scoring="f1", cv=cv).fit(X_tr, y_tr)
tuned = {}
for name, g in [("logistic regression", gl), ("random forest", gr)]:
    n = len(g.cv_results_["params"])
    i = g.best_index_
    print(f"{name}: {n} combinations, {n * 5} fits | best {g.best_params_} | CV F1 {g.cv_results_['mean_test_score'][i]:.3f} (std {g.cv_results_['std_test_score'][i]:.3f})")
    tuned[name] = g.best_estimator_

# Choose the threshold on validation data, then evaluate on the test set.
print("\n== 6. Threshold by cost (validation) ==")
grid = np.round(np.arange(0.10, 0.9001, 0.05), 2)
chosen = {}
for name, m in tuned.items():
    p = m.predict_proba(X_va)[:, 1]
    costs = {t: cost(y_va, (p >= t).astype(int)) for t in grid}
    t = min(costs, key=lambda k: (costs[k], k))
    chosen[name] = (t, costs[t])
    print(f"{name}: cheapest threshold {t:.2f}, validation cost INR {costs[t]:,}")

# model choice is made on VALIDATION cost (ties -> the more explainable logistic regression)
selected = min(chosen, key=lambda k: (chosen[k][1], k != "logistic regression"))
print("selected on validation cost:", selected)

print("\n== Test set (used once, after thresholds and model were fixed) ==")
no_action, offer_all = COST_MISS * int(y_te.sum()), COST_OFFER * int((y_te == 0).sum())
print(f"no action: INR {no_action:,} | offer everybody: INR {offer_all:,}")
test_res = {}
for name, m in tuned.items():
    t = chosen[name][0]
    pred = (m.predict_proba(X_te)[:, 1] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    s = scores(y_te, pred)
    test_res[name] = dict(cost=cost(y_te, pred), **s)
    print(f"{name} @ {t:.2f}: TN={tn} FP={fp} FN={fn} TP={tp} prec={s['prec']:.3f} rec={s['rec']:.3f} F1={s['f1']:.3f} cost INR {test_res[name]['cost']:,}")
r = test_res[selected]
print(f"bars for {selected}: cost {r['cost']:,} <= {int(0.6 * no_action):,}: {r['cost'] <= 0.6 * no_action} | recall>=0.55: {r['rec'] >= 0.55} | F1>=0.50: {r['f1'] >= 0.50}")

# Explain and save the selected model.
print("\n== 7. Explain, persist, score ==")
rf = tuned["random forest"]
names = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
print("top 5 random-forest importances:\n", imp.head(5).round(3).to_string())
lrm = tuned["logistic regression"]
coef = pd.Series(lrm.named_steps["clf"].coef_[0], index=lrm.named_steps["prep"].get_feature_names_out())
for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
    print(f"logistic coef {f}: {coef[f]:+.2f}")

model = tuned[selected]
joblib.dump(model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
thr = chosen[selected][0]
same = np.array_equal(model.predict_proba(X_te), reloaded.predict_proba(X_te))
print(f"reload reproduces test probabilities exactly: {same} | threshold used: {thr:.2f}")
out = pd.DataFrame({"subscriber_id": df.loc[X_te.index, "subscriber_id"].values,
                    "churn_probability": reloaded.predict_proba(X_te)[:, 1], "churned": y_te.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("outputs/test_scores.csv rows:", len(out))