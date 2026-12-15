"""Score new customers with the saved pipeline. Labels are not required.

PYTHONPATH=notebooks python scripts/infer.py path/to/customers.csv
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.config import PROJECT_DIR
from src.features import prepare_frame


def score_file(path):
    bundle_path = PROJECT_DIR / "models" / "retention_pipeline.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError("Train the study before scoring. The pipeline file is missing.")
    bundle = joblib.load(bundle_path)
    frame = pd.read_csv(path)
    prepared, _ = prepare_frame(frame, bundle["feature_set"], require_target=False)
    probabilities = bundle["calibrator"].predict_proba(prepared)[:, 1]
    output = pd.DataFrame({"customer_id": frame["customer_id"], "churn_probability": probabilities})
    destination = Path(path).with_name(Path(path).stem + "_scored.csv")
    output.to_csv(destination, index=False)
    return destination


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass one CSV of customers.")
    print(score_file(sys.argv[1]))
