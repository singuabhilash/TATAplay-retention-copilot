"""Part D task 3: validated structured extraction with retry and graceful failure. Run: python part_d_extract.py"""
import json
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm

ROLE = {"system": "system", "human": "user", "ai": "assistant"}


class TicketRecord(BaseModel):
    """One support ticket reduced to four validated fields."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)
prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. You read one customer support ticket and return one JSON object with the fields "
               "subscriber_id, category, urgency and wants_refund. Reply with the JSON object only.\n{format_instructions}"),
    ("human", "{ticket}"),                                   # exactly the ticket text, nothing else
]).partial(format_instructions=parser.get_format_instructions())


def to_llm(prompt_value):
    """Pipeline step: prompt value -> chat messages -> API call -> reply text."""
    return llm_client.call_llm(to_dicts(prompt_value.to_messages()))


def to_dicts(messages):
    """Convert LangChain messages into the role/content dictionaries the API expects."""
    return [{"role": ROLE[m.type], "content": m.content} for m in messages]


generate = prompt | to_llm                                   # generate | parser is the full chain


def extract(ticket_text, max_retries=2):
    """Run one ticket; on a parse/validation failure feed the bad reply and the error back, up to max_retries times.
    Returns (record or None, attempts, first_failure_reply or None)."""
    messages = to_dicts(prompt.invoke({"ticket": ticket_text}).to_messages())
    raw = generate.invoke({"ticket": ticket_text})
    first_bad = None
    for attempt in range(max_retries + 1):
        try:
            return parser.parse(raw), attempt + 1, first_bad
        except (OutputParserException, ValidationError) as exc:
            if first_bad is None:
                first_bad = raw
            if attempt == max_retries:
                return None, attempt + 1, first_bad          # graceful failure: never crash the run
            messages = messages + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": f"VALIDATION ERROR: {exc}"}]
            raw = llm_client.call_llm(messages)


def failure_kind(raw):
    """Classify a first-attempt failure: unreadable ticket, chatty prose, or schema break (urgency / category)."""
    if raw.startswith("I am unable"):
        return "not JSON: unreadable ticket"
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return "not JSON: chatty prose"
    return "schema: urgency out of range" if not 1 <= d.get("urgency", 3) <= 5 else "schema: category outside list"


if __name__ == "__main__":
    tickets = pd.read_csv("data/raw/tickets.csv")
    mock_llm.reset(); llm_client.reset_stats()
    rows, kinds, records = [], {}, []
    for t in tickets.itertuples():
        rec, attempts, first_bad = extract(t.text)
        if first_bad is not None:
            k = failure_kind(first_bad)
            kinds[k] = kinds.get(k, 0) + 1
        status = "valid" if rec else "manual_review"
        if rec:
            records.append(rec)
        rows.append({"ticket_id": t.ticket_id, "status": status, "attempts": attempts,
                     "record": json.loads(rec.model_dump_json()) if rec else None})
    with open("outputs/ticket_extractions.jsonl", "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    df = pd.DataFrame(rows)
    print("valid on first attempt:", int(((df.status == "valid") & (df.attempts == 1)).sum()))
    print("valid after one retry:", int(((df.status == "valid") & (df.attempts == 2)).sum()))
    print("valid after two retries:", int(((df.status == "valid") & (df.attempts == 3)).sum()))
    print("manual_review:", int((df.status == "manual_review").sum()))
    print("first-attempt failures:", sum(kinds.values()), kinds)
    print("rate limits recovered:", llm_client.stats["rate_limited_recovered"])
    print("among valid records: wants_refund true =", sum(r.wants_refund for r in records),
          "| null subscriber_id =", sum(r.subscriber_id is None for r in records), "| total valid =", len(records))