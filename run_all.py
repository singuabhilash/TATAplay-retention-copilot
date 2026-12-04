"""Run each project step in order."""
import subprocess
import sys

STEPS = (
    "generate_data.py",
    "part_a_clean.py",
    "part_b_churn.py",
    "part_c_segments.py",
    "part_d_classify.py",
    "part_d_extract.py",
    "part_d_rag.py",
    "copilot.py",
)


def main():
    for step in STEPS:
        print(f"\n===== {step} =====", flush=True)
        result = subprocess.run([sys.executable, step])
        if result.returncode:
            raise SystemExit(f"{step} failed")
    print("\nall steps finished")


if __name__ == "__main__":
    main()
