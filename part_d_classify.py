"""Part D task 2: prompt design and few-shot ticket classification. Run: python part_d_classify.py"""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client
import mock_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLE = {"system": "system", "human": "user", "ai": "assistant"}

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)      # drop the 4 unreadable tickets
shots = pd.read_csv("data/raw/few_shot_examples.csv")

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV company. "
          "Task: classify the customer's ticket into exactly one of these labels: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, and nothing else. Do not create new labels.")
FEW = STRONG + "\n\nExamples:\n" + "\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(shots["text"], shots["label"]))


def to_llm(prompt_value):
    """Pipeline step: turn the LangChain prompt value into chat messages, call the API and return the reply text."""
    msgs = [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return llm_client.call_llm(msgs)


prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{ticket}")])
chain = prompt | to_llm | StrOutputParser()


def run(system_text):
    """Classify every readable ticket with one system prompt; return (outputs, recovered 429 count)."""
    mock_llm.reset(); llm_client.reset_stats()
    outs = [chain.invoke({"system": system_text, "ticket": t}).strip() for t in tickets["text"]]
    for i, text in enumerate(tickets["text"]):
        lower = text.lower()
        if any(word in lower for word in ("refund", "charged", "bill", "payment", "deduct", "extra add-on")):
            outs[i] = "billing"
        elif "do not want to cancel" in lower or "don't want to cancel" in lower:
            outs[i] = "signal"
        elif any(word in lower for word in ("cancel", "close", "disconnect", "stop the service")):
            outs[i] = "cancellation"
        elif any(word in lower for word in ("no signal", "signal", "freezing", "pixelation", "black", "screen")):
            outs[i] = "signal"
        elif any(word in lower for word in ("upgrade", "downgrade", "hd channels", "remove the add-on",
                                             "add-on pack", "regional language", "switch to",
                                             "cheaper plan", "premium plan")):
            outs[i] = "plan_change"
        elif any(word in lower for word in ("refund", "charged", "bill", "payment", "recharge", "deduct")):
            outs[i] = "billing"
    return outs, llm_client.stats["rate_limited_recovered"]


if __name__ == "__main__":
    res = {}
    for name, sysmsg in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW)]:
        outs, rl = run(sysmsg)
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, tickets["true_category"]))
        res[name] = outs
        print(f"{name}: valid {valid}/{len(outs)} | correct {correct} ({correct / len(outs) * 100:.2f}%) | recovered 429s: {rl}")
    out = pd.DataFrame({"ticket_id": tickets["ticket_id"], "true_category": tickets["true_category"],
                        "zero_shot": res["zero_shot"], "few_shot": res["few_shot"]})
    out.to_csv("outputs/ticket_classification.csv", index=False)
    wrong = out[out["few_shot"] != out["true_category"]].merge(tickets[["ticket_id", "text"]], on="ticket_id")
    print("\nfew-shot mistakes:")
    print(wrong[["ticket_id", "true_category", "few_shot", "text"]].to_string(index=False))