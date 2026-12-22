# Title: Validate dataset integrity, probabilities, customer IDs, and empty segments
# Explanation: Ensure schema checks, missing-value handling, and filter boundaries work deterministically.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

from src.copilot.schemas import SegmentFilters
from src.copilot.store import get_store, normalize_customer_id
from src.copilot.tools import (
    get_customer_churn_drivers,
    get_customer_churn_prediction,
    get_customer_profile,
    get_revenue_at_risk,
    get_segment_analysis,
)
from src.features import revenue_identity_gap, validate_raw_frame


@pytest.fixture(scope="module")
def store():
    # Title: Provide shared AnalyticsStore fixture for validation tests
    # Explanation: Reuse one initialized store across tests for fast execution.
    return get_store()


def test_dataset_schema_and_row_count(store):
    # Title: Verify dataset schema and 100,000 customer rows
    # Explanation: Confirm all required raw columns exist and row count matches specification.
    assert len(store.frame) == 100_000
    raw_cols = pd.read_csv(store.data_path, nrows=5)
    validated = validate_raw_frame(raw_cols, require_target=True)
    assert len(validated.columns) == 37


def test_missing_values_are_isolated_and_handled(store):
    # Title: Check missing values across dataset and model outputs
    # Explanation: Verify only nps_score has missing inputs and model probabilities contain zero NaNs.
    raw = pd.read_csv(store.data_path)
    missing_by_col = raw.isna().sum()
    cols_with_missing = set(missing_by_col[missing_by_col > 0].index)
    assert cols_with_missing == {"nps_score"}
    assert int(raw["nps_score"].isna().sum()) == 30_039
    assert int(store.frame["churn_probability"].isna().sum()) == 0


def test_no_duplicate_customer_ids(store):
    # Title: Confirm customer_id uniqueness and duplicate rejection
    # Explanation: Check zero duplicates in dataset and verify validate_raw_frame rejects duplicates.
    assert int(store.frame["customer_id"].duplicated().sum()) == 0
    dup = pd.read_csv(store.data_path, nrows=2)
    dup.loc[1, "customer_id"] = dup.loc[0, "customer_id"]
    with pytest.raises(ValueError, match="duplicated"):
        validate_raw_frame(dup)


def test_probability_ranges_and_calibration_sanity(store):
    # Title: Check calibrated churn probability bounds and calibration alignment
    # Explanation: Confirm all probabilities lie strictly in (0, 1) and align with observed churn rate.
    probs = store.frame["churn_probability"].to_numpy()
    assert np.all(np.isfinite(probs))
    assert float(probs.min()) > 0.0
    assert float(probs.max()) < 1.0
    observed_rate = float(store.frame["churn"].mean())
    assert abs(float(probs.mean()) - observed_rate) < 0.005


def test_revenue_consistency_identity(store):
    # Title: Verify total_revenue equals tenure_months times monthly_charges
    # Explanation: Confirm historical revenue identity holds to floating-point precision.
    assert store.revenue_identity_gap < 1e-9
    sample = pd.read_csv(store.data_path, nrows=10)
    assert revenue_identity_gap(sample) < 1e-9


def test_invalid_customer_ids_handled_gracefully(store):
    # Title: Test non-existent and malformed customer IDs
    # Explanation: Return clean not_found responses instead of raising unhandled exceptions.
    for bad_id in ("CUST-999999", "CUST-000000", -42, "DOES-NOT-EXIST"):
        prof = get_customer_profile(bad_id, store=store)
        pred = get_customer_churn_prediction(bad_id, store=store)
        drv = get_customer_churn_drivers(bad_id, store=store)
        assert prof["status"] == "not_found"
        assert pred["status"] == "not_found"
        assert drv["status"] == "not_found"
        assert prof["customers_analyzed"] == 0

    assert normalize_customer_id(123) == "CUST-000123"
    assert normalize_customer_id("cust-45") == "CUST-000045"


def test_empty_segments_and_invalid_filter_bounds(store):
    # Title: Test empty segment filters and invalid filter parameters
    # Explanation: Ensure empty segments return structured empty_segment status and bad enums raise ValidationError.
    impossible = SegmentFilters(subscription_tier=["Basic"], min_monthly_charges=90.0)
    seg = get_segment_analysis(impossible, store=store)
    rev = get_revenue_at_risk(impossible, store=store)
    assert seg["status"] == "empty_segment"
    assert seg["customers_analyzed"] == 0
    assert rev["status"] == "empty_segment"

    with pytest.raises(ValidationError):
        SegmentFilters(subscription_tier=["PlatinumUltra"])
    with pytest.raises(ValidationError):
        SegmentFilters(min_tenure_months=36, max_tenure_months=12)
    with pytest.raises(ValidationError):
        SegmentFilters(auto_renew=5)
