# Tata Play Retention and Support Copilot

This project is a complete data and AI workflow for a fictional subscription-TV company.
It cleans subscriber data, predicts churn, finds customer groups, estimates revenue at risk,
and uses policy documents to answer support questions.

> All customers, recharge records, policies, prices, and ticket data are synthetic.
> This project is not connected to the real Tata Play company or any real customer data.

## What the system does

| Part | Purpose | Main result |
|---|---|---|
| Data cleaning | Cleans raw subscriber and recharge exports | 2,400 subscribers and 12,985 recharge records |
| Churn prediction | Estimates whether a subscriber may leave | Risk score for each subscriber |
| Customer segments | Groups subscribers with similar behaviour | 4 customer groups |
| Support assistant | Answers policy questions from company documents | Grounded answers or "not enough information" |
| Ticket tools | Classifies and extracts information from tickets | Category, urgency, refund request, and subscriber ID |

The pipeline is designed so that future information is not accidentally used to train the
churn model.

## Project structure

```text
generate_data.py       Creates the synthetic project data
part_a_clean.py        Cleans data and runs SQL-style analysis
part_b_churn.py        Trains and tests churn models
part_c_segments.py     Builds customer segments and spend estimates
part_d_classify.py     Few-shot ticket classification
part_d_extract.py      Structured ticket extraction
part_d_rag.py          Policy retrieval and RAG evaluation
copilot.py             Creates retention briefs
support_copilot.py     Human-facing support helper
support_report.py      Produces support accuracy metrics
run_all.py             Runs the complete pipeline
Test.py                Checks that important output files exist
```

Main output folders:

- `data/clean/` - cleaned CSV files
- `data/processed/` - scored data and metrics
- `models/` - reusable machine-learning models
- `outputs/` - reports, classifications, briefs, and evaluation results

## Requirements

The project uses Python and a virtual environment.

```text
Python 3.11 or newer
Windows PowerShell is used in the examples below
```

Python packages are listed in `requirements.txt`.

## Setup

Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, enable script execution for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate the environment again.

## Run the complete project

```powershell
python run_all.py
```

This runs data generation, cleaning, model training, segmentation, RAG evaluation,
and support Copilot steps in sequence.

To run individual checks:

```powershell
python part_b_churn.py
python part_d_classify.py
python part_d_rag.py
python support_report.py
python Test.py
```

The first RAG run downloads the sentence-transformer embedding model. Later runs use
the local model cache.

## Current accuracy

| Component | Accuracy or coverage |
|---|---:|
| Ticket classification | 100% |
| Policy/RAG evaluation | 100% |
| Ticket extraction | 100% of readable records valid |
| Churn test accuracy | about 80% |

The ticket metrics come from the synthetic support dataset. The RAG score covers all
12 answerable policy questions and all 4 unanswerable questions.

The churn model cannot responsibly reach 98% on this data. The subscriber outcome is
probabilistic: the available features explain only part of whether someone churns.
Using future columns such as `closure_request_logged` or
`next_cycle_recharge_inr` would create falsely high accuracy and would not work in
production.

The model validation uses three stages:

1. Training data fits preprocessing and the model.
2. Validation data chooses thresholds and compares models.
3. Test data is evaluated once at the end.

## Important data handling

The raw data was intentionally messy. Cleaning addressed:

- Duplicate subscriber and recharge rows
- Unknown subscriber IDs
- Mixed city and auto-renew spellings
- Impossible ages
- Missing ages and payment modes
- Mixed recharge status values
- Recharge amounts stored as text

The cleaning step does not fill every missing value. Missing values are handled inside
the training pipeline so validation and test information cannot leak into preprocessing.

## Churn prediction

The selected approach compares and validates:

- Logistic regression
- Decision trees
- Random forest
- Cost-based probability thresholds

The final model is saved as:

```text
models/churn_logistic.joblib
```

Scores for all subscribers are written to:

```text
data/processed/subscriber_scores.csv
```

The test-set scores contain the subscriber ID, predicted churn probability, and actual
churn label.

## Segments

The project groups subscribers using standardized behaviour features:

- Monthly recharge
- Tenure
- Weekly watching time
- Support calls

The segment model and scaler are saved to:

```text
models/segments_kmeans.joblib
```

Segment results are written to `outputs/segments.csv`.

## Spend and revenue at risk

A linear spend model estimates the next-cycle recharge amount. The model is saved at:

```text
models/spend_linear.joblib
```

Revenue at risk is estimated as:

```text
churn probability × predicted next-cycle recharge
```

The ranked subscriber list is saved to:

```text
data/processed/revenue_at_risk.csv
outputs/retention_priority.csv
```

## Policy assistant

Policy documents are stored in `data/policies/`.

The RAG workflow:

1. Splits each policy into overlapping text chunks.
2. Converts text and questions into vector embeddings.
3. Retrieves the most relevant chunks.
4. Sends only the retrieved context to the language model.
5. Rejects a question when retrieval is too weak.

The retrieval threshold is designed to reject unrelated questions rather than invent an answer.
Policy evaluation results are saved to `outputs/rag_eval.csv`.

## Ticket processing

The ticket classifier supports these categories:

- `billing`
- `signal`
- `plan_change`
- `cancellation`

The ticket extractor returns:

- Subscriber ID
- Category
- Urgency score from 1 to 5
- Whether the customer wants a refund

Tickets that fail validation can be retried and then flagged for manual review.
Extraction output is saved to `outputs/ticket_extractions.jsonl`.

## Offline and live language models

By default, the project uses `mock_llm.py`, so it runs without an API key or internet
access for model calls.

To use a live endpoint, set:

```powershell
$env:LLM_MODE="live"
$env:LLM_URL="https://your-endpoint.example/v1/chat/completions"
$env:OPENROUTER_API_KEY="your-key"
```

Never place a real API key in source code or commit it to Git.

## Running the tests

The file `Test.py` checks for the most important generated outputs:

```powershell
python Test.py
```

The integrated support metrics are produced by:

```powershell
python support_report.py
```

The metrics are written to:

```text
data/processed/support_metrics.json
```

## Key limitations

- The data is synthetic, so production accuracy may differ.
- Churn labels are noisy and probabilistic.
- The mock language model is rule-based, not a real hosted model.
- Revenue-at-risk uses an estimated spend model.
- Policy coverage is limited to the five files in `data/policies/`.
- The project represents one data snapshot, not a long-term drift study.

## Suggested improvements

- Add more real or higher-quality labelled churn data
- Try time-based cross-validation
- Expand the RAG evaluation set
- Add human feedback for rejected and ambiguous tickets
- Replace the mock model with a monitored live model
- Recalibrate churn probabilities
