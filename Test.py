import os

expected_files = [
    "outputs/churn_model.joblib",
    "outputs/test_scores.csv",
    "outputs/segments.csv",
    "outputs/retention_priority.csv",
    "outputs/retention_briefs.jsonl"
]

print("Checking capstone outputs...")
for path in expected_files:
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0
    status = f"[OK] ({size} bytes)" if exists and size > 0 else "[MISSING OR EMPTY]"
    print(f" - {path}: {status}")
    