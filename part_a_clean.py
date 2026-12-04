"""Part A: audit, clean, store and query. Run: python part_a_clean.py
Reads data/raw/*.csv, writes data/clean/*.csv and data/tataplay.db, runs sql/queries.sql.
No missing value is filled here: imputation belongs inside the Part B pipeline, after the split."""
import os
import re
import sqlite3

import pandas as pd

RAW, CLEAN, DB = "data/raw", "data/clean", "data/tataplay.db"
os.makedirs(CLEAN, exist_ok=True)


def audit(df, name):
    """Print shape, dtypes and per-column missing counts/percentages for one raw table."""
    print(f"\n=== AUDIT {name} === shape={df.shape}")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())


# Load the raw files and inspect their quality.
subs_raw = pd.read_csv(f"{RAW}/subscribers.csv")
rech_raw = pd.read_csv(f"{RAW}/recharges.csv")
plans = pd.read_csv(f"{RAW}/plans.csv")

audit(subs_raw, "subscribers")
audit(rech_raw, "recharges")

amt_numeric = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
audit_fig = {
    "subscribers rows": len(subs_raw),
    "subscribers exact duplicate rows": int(subs_raw.duplicated().sum()),
    "distinct subscriber_id": subs_raw["subscriber_id"].nunique(),
    "blank age": int(subs_raw["age"].isna().sum()),
    "age outside 10-100": int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum()),
    "blank payment_mode": int(subs_raw["payment_mode"].isna().sum()),
    "distinct raw city spellings": subs_raw["city"].nunique(),
    "distinct raw auto_renew spellings": subs_raw["auto_renew"].nunique(),
    "blank next_cycle_recharge_inr": int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
    "recharges rows": len(rech_raw),
    "recharges exact duplicate rows": int(rech_raw.duplicated().sum()),
    "distinct recharge_id": rech_raw["recharge_id"].nunique(),
    "amount_inr not plain numbers": int(amt_numeric.isna().sum()),
    "distinct raw status spellings": rech_raw["status"].nunique(),
    "recharge rows with unknown subscriber": int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()),
}
print("\n=== AUDIT FIGURES ===")
for k, v in audit_fig.items():
    print(f"{k}: {v}")

# Clean subscriber records.
subs = subs_raw.drop_duplicates().copy()
n_dups_removed = len(subs_raw) - len(subs)

CITY_MAP = {"bangalore": "bengaluru", "bombay": "mumbai", "madras": "chennai",
            "calcutta": "kolkata", "new delhi": "delhi", "hyd": "hyderabad"}
city_key = subs["city"].str.strip().str.lower().replace(CITY_MAP)
n_city_changed = int((subs["city"] != city_key.str.title()).sum())
subs["city"] = city_key.str.title()

AUTO_MAP = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
auto_clean = subs["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
n_auto_changed = int((subs["auto_renew"] != auto_clean).sum())
subs["auto_renew"] = auto_clean

bad_age = (subs["age"] < 10) | (subs["age"] > 100)
n_bad_age = int(bad_age.sum())
subs.loc[bad_age, "age"] = float("nan")

print("\n=== CLEAN SUBSCRIBERS ===")
print("rows:", len(subs))
print(subs["city"].value_counts().to_string())
print(subs["auto_renew"].value_counts().to_string())
print("missing age:", int(subs["age"].isna().sum()), "| missing payment_mode:", int(subs["payment_mode"].isna().sum()))
print(f"churned: {int(subs['churned'].sum())} ({subs['churned'].mean() * 100:.2f}%)")

# Clean recharge records.
rech = rech_raw.drop_duplicates().copy()
n_rech_dups = len(rech_raw) - len(rech)
known = rech["subscriber_id"].isin(subs["subscriber_id"])
n_orphans = int((~known).sum())
rech = rech[known].copy()

rech["status"] = rech["status"].str.strip().str.lower()

num = pd.to_numeric(rech["amount_inr"], errors="coerce")
bad_amt = num.isna()
monthly = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
n_rebuilt = int(bad_amt.sum())
rech["amount_inr"] = num.where(~bad_amt, monthly)
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

print("\n=== CLEAN RECHARGES ===")
print("rows:", len(rech), "| amounts rebuilt:", n_rebuilt)
print(rech["status"].value_counts().to_string())
print("total successful amount:", rech.loc[rech["status"] == "success", "amount_inr"].sum())

# Save the cleaned files and record the cleaning rules.
subs.to_csv(f"{CLEAN}/subscribers.csv", index=False)
rech.to_csv(f"{CLEAN}/recharges.csv", index=False)
plans.to_csv(f"{CLEAN}/plans.csv", index=False)

rules = pd.DataFrame([
    ("subscribers: drop exact duplicate rows", n_dups_removed),
    ("subscribers: city standardised (trim, case, alias map)", n_city_changed),
    ("subscribers: auto_renew mapped to Yes/No", n_auto_changed),
    ("subscribers: age outside 10-100 set to missing", n_bad_age),
    ("recharges: drop exact duplicate rows", n_rech_dups),
    ("recharges: drop rows with unknown subscriber", n_orphans),
    ("recharges: amount_inr rebuilt from monthly_recharge_inr", n_rebuilt),
], columns=["rule", "changed"])
print("\n=== CLEANING RULES ===")
print(rules.to_string(index=False))

# Store the cleaned tables in SQLite.
if os.path.exists(DB):
    os.remove(DB)
con = sqlite3.connect(DB)
subs.to_sql("subscribers", con, index=False)
# store dates as ISO text so SQL ordering is chronological
rech_db = rech.copy()
rech_db["recharge_date"] = rech_db["recharge_date"].dt.strftime("%Y-%m-%d")
rech_db.to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)

# Run the analysis queries.
with open("sql/queries.sql") as f:
    text = f.read()
stmts = [s.strip() for s in text.split(";") if re.search(r"SELECT|WITH", s)]
q1, q2, q3, q4 = [pd.read_sql_query(s, con) for s in stmts]

print("\n=== Q1 revenue by plan ===")
print(q1.round(2).to_string(index=False))
chk = (rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
       .merge(plans, on="plan_id").groupby("plan_name")["amount_inr"].agg(["sum", "mean"]))
print("pandas check (Premium):", chk.loc["Premium"].round(2).to_dict())

print("\n=== Q2 never successfully recharged ===")
print("subscribers:", len(q2), "| tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

print("\n=== Q3 ranking within city ===")
print(q3.groupby("city").apply(lambda g: int((g["rnk"] == 1).sum()), include_groups=False).to_string())
print("ROW_NUMBER()=1 per city:", q3[q3["row_num"] == 1].groupby("city").size().unique().tolist())
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

print("\n=== Q4 running total TP00010 ===")
print(q4.to_string(index=False))
con.close()