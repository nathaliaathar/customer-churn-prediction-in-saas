"""Fit the retention study from the raw snapshot.

Run from the project root:
PYTHONPATH=notebooks python scripts/train.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.study import main

if __name__ == "__main__":
    main()
