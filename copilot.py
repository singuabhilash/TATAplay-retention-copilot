"""Part D task 5: the Retention Copilot. Run: python copilot.py
For each subscriber in outputs/retention_priority.csv: read facts from SQLite, re-score with the saved model,
retrieve policy chunks, ask the (mock) LLM for a brief, validate it with Pydantic and write outputs/retention_briefs.jsonl."""
import glob
import json
import os
import joblib
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import llm_client
import mock_llm
from features import FEATURES, build_feature_table
from part_d_rag import retrieve

DB = "data/tataplay.db"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "churn_model.joblib")
MODEL = joblib.load(MODEL_PATH)
segments_df = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
segment_col = "segment_name" if "segment_name" in segments_df.columns else segments_df.columns[0]
SEGMENTS = segments_df[segment_col]
POLICY_FILES = {os.path.basename(p) for p in glob.glob("data/policies/*.txt")}
EXPECTED_SOURCE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    """A validated retention brief for one subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
SYSTEM = ("RETENTION BRIEF. You write a retention brief for one subscriber. Reply with one JSON object only. "
          "Use only the policy context provided.\n" + parser.get_format_instructions())


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, failed):
    """The rule verifiable from the policy text (offers apply only to High-risk subscribers)."""
    if band == "High" and failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if band == "High" and tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def build_row(con, sid):
    """Read the subscriber and their recharges with SQL and build the full model feature row with the shared features code."""
    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    return build_feature_table(sub, rech).replace({None: np.nan})       # None from SQLite -> NaN, as in Part B


def build_brief(subscriber_id, prob_from_file):
    """Build and validate one retention brief; return a dict with facts, brief, checks and attempts."""
    con = sqlite3.connect(DB)
    tenure = int(con.execute("SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (subscriber_id,)).fetchone()[0])
    failed = int(con.execute("SELECT COUNT(*) FROM recharges WHERE subscriber_id = ? AND status = 'failed'", (subscriber_id,)).fetchone()[0])
    row = build_row(con, subscriber_id)
    con.close()
    assert int(row["n_failed_6m"].iloc[0]) == failed and int(row["tenure_months"].iloc[0]) == tenure

    rescored = float(MODEL.predict_proba(row[FEATURES])[0, 1])
    assert abs(rescored - prob_from_file) < 1e-4, f"{subscriber_id}: file {prob_from_file:.4f} vs re-scored {rescored:.4f}"
    band = risk_band(prob_from_file)
    segment = SEGMENTS[subscriber_id]

    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in retrieve(query, 3))
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(failed)}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    brief, error, attempts = None, None, 0
    for attempts in range(1, 4):                                  # first try + up to 2 retries
        raw = llm_client.call_llm(messages)
        try:
            brief = parser.parse(raw)
            if brief.subscriber_id != subscriber_id or brief.risk_band != band:
                raise ValueError("subscriber_id or risk_band does not match the facts that were sent")
            if brief.policy_source not in POLICY_FILES:
                raise ValueError(f"policy_source {brief.policy_source!r} is not a real policy file")
            error = None
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            brief, error = None, str(exc)
            messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": f"VALIDATION ERROR: {exc}"}]
    facts = {
        "subscriber_id": str(subscriber_id),
        "risk_band": str(band),
        "churn_probability": float(round(prob_from_file, 4)),
        "rescored_probability": float(round(rescored, 4)),
        "tenure_months": int(tenure),
        "failed_recharges_6m": int(failed),
        "segment": str(segment)
        } 
    ok_rule = brief is not None and brief.recommended_action == expected_action(band, tenure, failed) and brief.policy_source == EXPECTED_SOURCE
    return {"facts": facts, "brief": json.loads(brief.model_dump_json()) if brief else None,
            "valid": brief is not None, "follows_rule": bool(ok_rule), "attempts": attempts, "error": error}


if __name__ == "__main__":
    prio = pd.read_csv("outputs/retention_priority.csv")
    mock_llm.reset(); llm_client.reset_stats()
    results = [build_brief(r.subscriber_id, float(r.churn_probability)) for r in prio.itertuples()]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in results) + "\n")
    print("valid briefs:", sum(r["valid"] for r in results), "of", len(results), "| follow the rule:", sum(r["follows_rule"] for r in results))
    print("per risk band:", pd.Series([r["facts"]["risk_band"] for r in results]).value_counts().to_dict())
    print("per action:", pd.Series([r["brief"]["recommended_action"] for r in results if r["brief"]]).value_counts().to_dict())
    tab = pd.DataFrame([{**r["facts"], "action": (r["brief"] or {}).get("recommended_action"), "rule_ok": r["follows_rule"]} for r in results])
    print(tab[["subscriber_id", "churn_probability", "risk_band", "tenure_months", "failed_recharges_6m", "action", "rule_ok"]].to_string(index=False))
    print("rate limits recovered:", llm_client.stats["rate_limited_recovered"])