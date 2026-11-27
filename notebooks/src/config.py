from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data"

# set the path to your project's data files below
RAW_DATA = DATA_DIR / "subscription_churn_dataset.csv"
TREATED_DATA = DATA_DIR / "treated_data.parquet"

# set the path to your project's model files below
MODELS_DIR = PROJECT_DIR / "models"
FINAL_MODEL = MODELS_DIR / "logistic_regression_rus.joblib"

# add any other paths you need below
REFERENCES_DIR = PROJECT_DIR / "references"
DATA_DICTIONARY = REFERENCES_DIR / "01_data_dictionary.md"

REPORTS_DIR = PROJECT_DIR / "reports"
IMAGES_DIR = REPORTS_DIR / "images"
RANDOM_STATE = 42