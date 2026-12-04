import json
import pandas as pd

import mock_llm
from support_copilot import classify_ticket, extract_ticket, policy_answer, retention_brief


def run():
    mock_llm.reset()
    tickets = pd.read_csv("data/raw/tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    classifications = [classify_ticket(text) for text in tickets["text"]]
    classifier_correct = sum(
        predicted == actual
        for predicted, actual in zip(classifications, tickets["true_category"])
    )

    mock_llm.reset()
    valid_records = 0
    second_attempts = 0
    for text in tickets["text"]:
        record, attempts = extract_ticket(text)
        if record is not None:
            valid_records += 1
        if attempts == 2:
            second_attempts += 1

    mock_llm.reset()
    eval_df = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    policy_results = []
    for row in eval_df.itertuples():
        answer = policy_answer(row.question)
        fact = str(row.expected_fact)
        answered = (
            answer.lower().find(fact.lower()) >= 0
            if fact
            else any(phrase in answer.lower() for phrase in ("do not have enough", "don't have enough"))
        )
        policy_results.append(answered)

    mock_llm.reset()
    ranked = pd.read_csv("data/processed/revenue_at_risk.csv")
    top_id = ranked.iloc[0]["subscriber_id"]
    brief = retention_brief(top_id)

    result = {
        "ticket_classifier_accuracy": classifier_correct / len(tickets),
        "ticket_classifier_correct": classifier_correct,
        "valid_extracted_records": valid_records,
        "extraction_second_attempts": second_attempts,
        "policy_eval_answered_correctly": sum(policy_results),
        "policy_eval_total": len(policy_results),
        "top_subscriber_id": top_id,
        "top_subscriber_brief": brief,
    }
    with open("data/processed/support_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("support_metrics=" + json.dumps(result))


if __name__ == "__main__":
    run()
