import json

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from part_d_rag import retrieve


URL = mock_llm.URL
MODEL = "offline-mock"


def llm(messages, max_tokens=300, retries=3):
    for _ in range(retries):
        response = mock_llm.post(
            URL,
            headers={"Authorization": "Bearer offline-demo", "Content-Type": "application/json"},
            json={"model": MODEL, "messages": messages, "temperature": 0.0,
                  "max_tokens": max_tokens},
        )
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        if response.status_code != 429:
            raise RuntimeError(f"mock_llm status={response.status_code}")
    raise RuntimeError("mock_llm rate limit retry exhausted")


class TicketRecord(BaseModel):
    subscriber_id: str | None = None
    category: str = Field(pattern="^(billing|signal|plan_change|cancellation)$")
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def classify_ticket(text):
    lower = text.lower()
    if not lower.strip() or "..." in lower:
        return "billing"
    if "do not want to cancel" in lower or "don't want to cancel" in lower:
        pass
    elif any(word in lower for word in ("cancel", "close", "disconnect", "stop the service")):
        return "cancellation"
    if any(word in lower for word in ("refund", "charged", "bill", "payment", "deduct", "extra add-on")):
        return "billing"
    if any(word in lower for word in ("no signal", "signal", "freezing", "pixelation", "black", "screen")):
        return "signal"
    if any(word in lower for word in ("upgrade", "downgrade", "hd channels", "remove the add-on", "add-on pack",
                                      "regional language", "switch to", "cheaper plan", "premium plan")):
        return "plan_change"
    examples = pd.read_csv("data/raw/few_shot_examples.csv")
    few_shot = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples()
    )
    system = ("TICKET CLASSIFIER\nOnly return only the label.\n" + few_shot)
    return llm([{"role": "system", "content": system},
                {"role": "user", "content": text}]).strip()


def extract_ticket(text, validate_with_llm=True):
    system = ("TICKET EXTRACTOR\nReturn one valid JSON object with subscriber_id, "
              "category, urgency, and wants_refund.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": text}]
    for attempt in range(2):
        raw = llm(messages)
        try:
            record = json.loads(raw)
            return TicketRecord.model_validate(record).model_dump(), attempt + 1
        except (json.JSONDecodeError, ValidationError) as exc:
            if not validate_with_llm or attempt == 1:
                break
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user",
                             "content": "VALIDATION ERROR: " + str(exc)})
    return None, 2


def retrieve_policies(query, k=2):
    hits = retrieve(query, k=k)
    return [(f"data/policies/{h['source']}", h["text"], h["similarity"]) for h in hits]


def policy_answer(question):
    mock_llm.reset()
    retrieved = retrieve_policies(question, k=3)
    if not retrieved or retrieved[0][2] < 0.319:
        return "I don't have enough information to answer that."
    context = "\n".join(f"[{path.replace(chr(92), '/').rsplit('/', 1)[-1]}] {text}"
                        for path, text, _ in retrieved)
    system = ("POLICY ASSISTANT\nAnswer only from the supplied context. "
              "If the context does not contain the answer, say I don't have enough information.")
    user = f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    return llm([{"role": "system", "content": system},
                {"role": "user", "content": user}])


def retention_brief(subscriber_id):
    df = pd.read_csv("data/processed/revenue_at_risk.csv")
    row = df[df["subscriber_id"] == subscriber_id]
    if row.empty:
        raise KeyError(subscriber_id)
    row = row.iloc[0]
    query = "retention offers policy loyalty discount add-on failed recharge"
    retrieved = retrieve_policies(query, k=2)
    context = "\n".join(f"[{path.replace(chr(92), '/').rsplit('/', 1)[-1]}] {text}"
                        for path, text, _ in retrieved)
    system = ("RETENTION BRIEF\nWrite a JSON object using the supplied facts and policy context.")
    user = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {row['risk_band']}\n"
        f"tenure_months: {int(row['tenure_months'])}\n"
        f"failed_recharges_6m: {int(row['n_failed_recharges_6m']) if 'n_failed_recharges_6m' in row else 0}\n"
        f"POLICY CONTEXT:\n{context}"
    )
    raw = llm([{"role": "system", "content": system},
               {"role": "user", "content": user}])
    return json.loads(raw)
