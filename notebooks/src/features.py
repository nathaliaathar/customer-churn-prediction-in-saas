"""Deterministic cleaning and fold-safe preprocessing.

Target-informed choices do not belong here. Columns are dropped only when
they are identifiers, exact duplicates of other columns, or dates that have
no prediction timestamp to measure from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

IDENTIFIER = "customer_id"
TARGET = "churn"
# Exact identity with tenure_months * monthly_charges. Checked before it is dropped.
REDUNDANT_VALUE = "total_revenue"
# No churn date exists, so a signup timestamp is not a point-in-time feature.
# Tenure already measures duration.
UNUSED_DATE = "signup_date"

NOMINAL = [
    "payment_method",
    "survey_feedback_sentiment",
    "gender",
    "country",
    "primary_device",
    "subscription_tier",
    "has_downloaded_content",
    "auto_renew",
    "survey_completed",
    "promotional_opt_in",
]
ORDINAL = {
    "contract_type": ["Monthly", "Quarterly", "Annual"],
    "activity_trend": ["Declining", "Stable", "Increasing"],
}
# Timing relative to the cancellation decision is not in the file.
SUSPICIOUS = ["cancellation_page_visits"]
ENGINEERED = ["nps_missing", "support_friction"]

EXCLUSION_REASONS = {
    IDENTIFIER: "Identifier. It does not describe behavior.",
    REDUNDANT_VALUE: "Equals tenure_months times monthly_charges on every row that passes the check.",
    UNUSED_DATE: "There is no prediction date, so signup_date cannot be turned into a lag. Tenure is the duration.",
}


def validate_raw_frame(frame, require_target=True):
    """Raise when the snapshot is missing columns or repeats a customer."""
    required = [IDENTIFIER, UNUSED_DATE, REDUNDANT_VALUE, "tenure_months", "monthly_charges", *NOMINAL, *ORDINAL]
    required += [
        "age",
        "logins_per_month",
        "last_login_days_ago",
        "avg_session_duration_min",
        "feature_usage_score",
        "discount_percentage",
        "payment_failures_count",
        "support_tickets_opened",
        "avg_resolution_time_hours",
        "unresolved_tickets",
        "complaints_filed",
        "csat_score",
        "emails_sent_last_30d",
        "email_open_rate_pct",
        "email_click_rate_pct",
        "nps_score",
        "product_feedback_score",
        "cancellation_page_visits",
        "referrals_made",
    ]
    if require_target:
        required.append(TARGET)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    duplicated = int(frame[IDENTIFIER].duplicated().sum())
    if duplicated:
        raise ValueError(f"{duplicated} duplicated customer ids.")
    return frame


def revenue_identity_gap(frame):
    """Largest absolute gap between total revenue and tenure times the monthly bill."""
    expected = frame["tenure_months"] * frame["monthly_charges"]
    return float((frame[REDUNDANT_VALUE] - expected).abs().max())


def prepare_frame(frame, feature_set="base", require_target=True):
    """Apply deterministic cleaning and an optional pre-specified feature set.

    feature_set is one of: base, no_cancellation, engineered, safer_engineered, no_survey.
    None of these choices uses the churn label.
    """
    validate_raw_frame(frame, require_target=require_target)
    gap = revenue_identity_gap(frame)
    if gap > 1e-6:
        raise ValueError(f"total_revenue is not tenure times monthly charges. Max gap {gap}.")
    prepared = frame.drop(columns=[REDUNDANT_VALUE, UNUSED_DATE]).copy()
    prepared["nps_missing"] = prepared["nps_score"].isna().astype(int)
    prepared["support_friction"] = (
        prepared["unresolved_tickets"].fillna(0) + prepared["complaints_filed"].fillna(0)
    )
    drop = []
    if feature_set == "base":
        drop = list(ENGINEERED)
    elif feature_set == "no_cancellation":
        drop = [*SUSPICIOUS, *ENGINEERED]
    elif feature_set == "engineered":
        drop = []
    elif feature_set == "safer_engineered":
        drop = list(SUSPICIOUS)
    elif feature_set == "no_survey":
        drop = ["survey_feedback_sentiment", "survey_completed", *ENGINEERED]
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return prepared.drop(columns=drop), gap


def numeric_columns(frame):
    """Numeric model inputs, excluding the id and the label."""
    blocked = {IDENTIFIER, TARGET, *NOMINAL, *ORDINAL}
    return [column for column in frame.columns if column not in blocked]


class FoldSafeNumeric(BaseEstimator, TransformerMixin):
    """Median-impute and scale. The scaler family is chosen inside fit."""

    def fit(self, X, y=None):
        frame = self._frame(X)
        self.columns_ = list(frame.columns)
        self.medians_ = frame.median(numeric_only=True)
        filled = frame.fillna(self.medians_)
        skew = filled.skew(numeric_only=True)
        kurtosis = filled.kurt(numeric_only=True)
        self.groups_ = {}
        self.scalers_ = {}
        for column in self.columns_:
            group = self._group(skew[column], kurtosis[column])
            scaler = self._new_scaler(group)
            values = filled[[column]]
            try:
                scaler.fit(values)
            except ValueError:
                group = "std"
                scaler = StandardScaler().fit(values)
            self.groups_[column] = group
            self.scalers_[column] = scaler
        return self

    def transform(self, X):
        frame = self._frame(X).reindex(columns=self.columns_)
        filled = frame.fillna(self.medians_)
        parts = [self.scalers_[column].transform(filled[[column]]) for column in self.columns_]
        return np.hstack(parts) if parts else np.empty((len(frame), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.groups_[column]}__{column}" for column in self.columns_])

    @staticmethod
    def _frame(X):
        if isinstance(X, pd.DataFrame):
            return X.apply(pd.to_numeric, errors="coerce")
        raise TypeError("FoldSafeNumeric expects a pandas DataFrame.")

    @staticmethod
    def _group(skew, kurtosis):
        if abs(skew) > 1 or kurtosis > 1:
            return "power"
        if kurtosis < 0:
            return "min_max"
        return "std"

    @staticmethod
    def _new_scaler(group):
        if group == "power":
            return PowerTransformer()
        if group == "min_max":
            return MinMaxScaler()
        return StandardScaler()


class SnapshotPreprocessor(BaseEstimator, TransformerMixin):
    """Encode one customer snapshot. Learned statistics are fit on the rows it sees."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X).copy()
        self.nominal_ = [column for column in NOMINAL if column in frame.columns]
        self.ordinal_ = [column for column in ORDINAL if column in frame.columns]
        self.numeric_ = numeric_columns(frame)
        if self.nominal_:
            nominal = frame[self.nominal_].astype("string").fillna("missing")
            self.one_hot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.one_hot_.fit(nominal)
        else:
            self.one_hot_ = None
        if self.ordinal_:
            self.ordinal_encoder_ = OrdinalEncoder(
                categories=[ORDINAL[column] for column in self.ordinal_],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self.ordinal_encoder_.fit(frame[self.ordinal_].astype("string").fillna("missing"))
        else:
            self.ordinal_encoder_ = None
        self.numeric_scaler_ = FoldSafeNumeric().fit(frame[self.numeric_]) if self.numeric_ else None
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        parts = []
        if self.one_hot_ is not None:
            nominal = frame[self.nominal_].astype("string").fillna("missing")
            parts.append(self.one_hot_.transform(nominal))
        if self.ordinal_encoder_ is not None:
            ordinal = frame[self.ordinal_].astype("string").fillna("missing")
            parts.append(self.ordinal_encoder_.transform(ordinal))
        if self.numeric_scaler_ is not None:
            parts.append(self.numeric_scaler_.transform(frame[self.numeric_]))
        return np.hstack(parts) if parts else np.empty((len(frame), 0))

    def get_feature_names_out(self, input_features=None):
        names = []
        if self.one_hot_ is not None:
            names.extend(self.one_hot_.get_feature_names_out(self.nominal_).tolist())
        if self.ordinal_encoder_ is not None:
            names.extend(self.ordinal_)
        if self.numeric_scaler_ is not None:
            names.extend(self.numeric_scaler_.get_feature_names_out().tolist())
        return np.array(names)


def make_preprocessor(frame):
    """Return an unfitted preprocessor. `frame` only declares which columns exist."""
    del frame
    return SnapshotPreprocessor()
