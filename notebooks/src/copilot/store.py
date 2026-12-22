# Title: Load validated customer snapshot, calibrated model, and SHAP explainer
# Explanation: Provide cached single-source-of-truth data access for both dashboard views and AI tools.

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import RANDOM_STATE, RAW_DATA
from src.copilot.config import (
    DECISION_DIR,
    DEFAULT_HORIZON_MONTHS,
    FEATURE_LABELS,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    NON_ACTIONABLE_FEATURES,
    PIPELINE_PATH,
    RETENTION_PLAYBOOK,
    get_logger,
)
from src.copilot.schemas import SegmentFilters
from src.features import IDENTIFIER, NOMINAL, ORDINAL, TARGET, prepare_frame
from src.offer_policy import split_customers

logger = get_logger(__name__)


def map_encoded_feature_to_raw(encoded_name: str) -> str:
    # Title: Map encoded preprocessor feature back to source column
    # Explanation: Group one-hot and scaled column names into business-readable raw features.
    name = str(encoded_name)
    for prefix in ("min_max__", "std__", "power__"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    if name in ORDINAL:
        return name
    for col in sorted(NOMINAL, key=len, reverse=True):
        if name.startswith(f"{col}_"):
            return col
    return name


def normalize_customer_id(customer_id: str | int) -> str:
    # Title: Standardize flexible customer ID inputs
    # Explanation: Convert '123', 'cust-123', or 'CUST-000123' into canonical 'CUST-000123' format.
    if isinstance(customer_id, (int, np.integer)):
        if int(customer_id) <= 0:
            return f"INVALID-{customer_id}"
        return f"CUST-{int(customer_id):06d}"
    text = str(customer_id).strip()
    if not text:
        return ""
    exact = re.fullmatch(r"(?i)cust[-_ ]?(\d{1,7})", text)
    if exact:
        num = int(exact.group(1))
        return f"CUST-{num:06d}" if num <= 999999 else f"CUST-{num}"
    digits = re.fullmatch(r"\d{1,7}", text)
    if digits:
        num = int(text)
        return f"CUST-{num:06d}" if num > 0 else f"INVALID-{text}"
    return text.upper()


class AnalyticsStore:
    def __init__(
        self,
        data_path: Path = RAW_DATA,
        pipeline_path: Path = PIPELINE_PATH,
        decision_dir: Path = DECISION_DIR,
    ) -> None:
        # Title: Initialize dataset, calibrated scores, splits, and SHAP explainer
        # Explanation: Score the customer base once and prebuild fast linear SHAP attributions.
        self.data_path = Path(data_path)
        self.pipeline_path = Path(pipeline_path)
        self.decision_dir = Path(decision_dir)

        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset missing at {self.data_path}")
        if not self.pipeline_path.exists():
            raise FileNotFoundError(f"Trained pipeline missing at {self.pipeline_path}")

        raw = pd.read_csv(self.data_path)
        self.bundle: dict[str, Any] = joblib.load(self.pipeline_path)
        self.feature_set: str = self.bundle["feature_set"]
        self.calibrator = self.bundle["calibrator"]
        self.ranker = self.bundle["ranker"]
        self.frozen_policy: dict[str, Any] = dict(self.bundle["policy"])

        prepared, self.revenue_identity_gap = prepare_frame(raw, self.feature_set, require_target=True)
        train_df, val_df, test_df = split_customers(prepared)

        split_series = pd.Series("train", index=raw.index, dtype="object")
        split_series.loc[val_df.index] = "validation"
        split_series.loc[test_df.index] = "test"

        model_features = prepared.drop(columns=[IDENTIFIER, TARGET])
        probabilities = self.calibrator.predict_proba(model_features)[:, 1]
        if np.any(np.isnan(probabilities)) or np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("Calibrated churn probabilities fell outside [0, 1].")

        df = raw.copy()
        df["split"] = split_series
        df["churn_probability"] = probabilities
        df["annual_revenue"] = df["monthly_charges"] * float(DEFAULT_HORIZON_MONTHS)
        df["expected_revenue_at_risk"] = df["churn_probability"] * df["annual_revenue"]
        df["risk_tier"] = np.select(
            [
                df["churn_probability"] >= HIGH_RISK_THRESHOLD,
                df["churn_probability"] >= MEDIUM_RISK_THRESHOLD,
            ],
            ["High", "Medium"],
            default="Low",
        )

        active_mask = df[TARGET] == 0
        df["active_risk_percentile"] = np.nan
        df.loc[active_mask, "active_risk_percentile"] = (
            df.loc[active_mask, "churn_probability"].rank(pct=True, method="average")
        )
        df["active_revenue_risk_rank"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        active_order = df.loc[active_mask, "expected_revenue_at_risk"].rank(
            ascending=False, method="first"
        ).astype(int)
        df.loc[active_mask, "active_revenue_risk_rank"] = active_order

        self.frame: pd.DataFrame = df
        self.model_features: pd.DataFrame = model_features
        self._id_to_pos: dict[str, int] = {
            cid: pos for pos, cid in enumerate(df[IDENTIFIER].tolist())
        }

        preprocessor = self.ranker.named_steps["preprocessor"]
        classifier = self.ranker.named_steps["classifier"]
        bg_sample = model_features.loc[train_df.index].sample(
            n=min(400, len(train_df)), random_state=RANDOM_STATE
        )
        bg_transformed = preprocessor.transform(bg_sample)
        self._preprocessor = preprocessor
        self._explainer = shap.LinearExplainer(classifier, bg_transformed)
        self.encoded_feature_names: list[str] = [
            str(n) for n in preprocessor.get_feature_names_out()
        ]
        self.encoded_to_raw: list[str] = [
            map_encoded_feature_to_raw(n) for n in self.encoded_feature_names
        ]
        self.raw_feature_names: list[str] = list(dict.fromkeys(self.encoded_to_raw))
        self._raw_group_indices: dict[str, list[int]] = {}
        for idx, raw_col in enumerate(self.encoded_to_raw):
            self._raw_group_indices.setdefault(raw_col, []).append(idx)

        self.benchmarks: dict[str, Any] = self._compute_benchmarks(df.loc[active_mask])
        self.summary: dict[str, Any] = self._load_summary()
        logger.info("AnalyticsStore initialized with %d customers.", len(self.frame))

    def _compute_benchmarks(self, active_df: pd.DataFrame) -> dict[str, Any]:
        # Title: Compute baseline medians and modes on active customers
        # Explanation: Provide reference values so customer SHAP drivers have clear context.
        bench: dict[str, Any] = {}
        for col in self.raw_feature_names:
            if col not in active_df.columns:
                continue
            series = active_df[col]
            if pd.api.types.is_numeric_dtype(series) and col not in {
                "auto_renew",
                "has_downloaded_content",
                "survey_completed",
                "promotional_opt_in",
            }:
                bench[col] = round(float(series.median()), 2)
            else:
                modes = series.mode(dropna=True)
                bench[col] = modes.iloc[0] if len(modes) else None
        return bench

    def _load_summary(self) -> dict[str, Any]:
        # Title: Read validated study summary JSON
        # Explanation: Load precomputed holdout metrics without retraining the model.
        summary_file = self.decision_dir / "summary.json"
        if summary_file.exists():
            return json.loads(summary_file.read_text())
        return {}

    def load_decision_table(self, filename: str) -> pd.DataFrame:
        # Title: Load a saved decision CSV artifact
        # Explanation: Expose model comparison, ablation, campaign, and SHAP tables.
        path = self.decision_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Decision artifact missing: {path}")
        return pd.read_csv(path)

    def get_customer_row(self, customer_id: str | int) -> pd.Series | None:
        # Title: Look up a single customer record by ID
        # Explanation: Return None cleanly when the normalized ID does not exist.
        cid = normalize_customer_id(customer_id)
        pos = self._id_to_pos.get(cid)
        if pos is None:
            return None
        return self.frame.iloc[pos]

    def filter_frame(self, filters: SegmentFilters | dict[str, Any] | None = None) -> pd.DataFrame:
        # Title: Filter customer records using validated SegmentFilters
        # Explanation: Apply cohort scope, categorical lists, and numeric thresholds consistently.
        parsed = (
            filters
            if isinstance(filters, SegmentFilters)
            else SegmentFilters(**(filters or {}))
        )
        df = self.frame
        mask = pd.Series(True, index=df.index)

        if parsed.scope == "active":
            mask &= df[TARGET] == 0
        elif parsed.scope == "churned":
            mask &= df[TARGET] == 1
        elif parsed.scope in {"validation", "test", "train"}:
            mask &= df["split"] == parsed.scope

        for col in (
            "subscription_tier",
            "contract_type",
            "activity_trend",
            "country",
            "payment_method",
            "survey_feedback_sentiment",
            "primary_device",
            "risk_tier",
        ):
            values = getattr(parsed, col)
            if values:
                mask &= df[col].isin(values)

        if parsed.auto_renew is not None:
            mask &= df["auto_renew"] == parsed.auto_renew
        if parsed.min_tenure_months is not None:
            mask &= df["tenure_months"] >= parsed.min_tenure_months
        if parsed.max_tenure_months is not None:
            mask &= df["tenure_months"] <= parsed.max_tenure_months
        if parsed.min_monthly_charges is not None:
            mask &= df["monthly_charges"] >= parsed.min_monthly_charges
        if parsed.max_monthly_charges is not None:
            mask &= df["monthly_charges"] <= parsed.max_monthly_charges
        if parsed.min_churn_probability is not None:
            mask &= df["churn_probability"] >= parsed.min_churn_probability
        if parsed.max_churn_probability is not None:
            mask &= df["churn_probability"] <= parsed.max_churn_probability
        if parsed.min_payment_failures is not None:
            mask &= df["payment_failures_count"] >= parsed.min_payment_failures
        if parsed.min_unresolved_tickets is not None:
            mask &= df["unresolved_tickets"] >= parsed.min_unresolved_tickets
        if parsed.min_cancellation_visits is not None:
            mask &= df["cancellation_page_visits"] >= parsed.min_cancellation_visits

        return df.loc[mask].copy()

    def explain_customer(self, customer_id: str | int, top_n: int = 8) -> dict[str, Any] | None:
        # Title: Compute exact SHAP churn drivers for one customer
        # Explanation: Aggregate encoded linear SHAP values into raw features with benchmarks and actions.
        cid = normalize_customer_id(customer_id)
        pos = self._id_to_pos.get(cid)
        if pos is None:
            return None

        row = self.frame.iloc[pos]
        x_one = self.model_features.iloc[[pos]]
        transformed = self._preprocessor.transform(x_one)
        shap_encoded = np.asarray(self._explainer.shap_values(transformed)).reshape(-1)

        raw_attributions = []
        for raw_col, idxs in self._raw_group_indices.items():
            val_shap = float(shap_encoded[idxs].sum())
            raw_val = row[raw_col]
            clean_val = None if pd.isna(raw_val) else (raw_val.item() if isinstance(raw_val, np.generic) else raw_val)
            bench_val = self.benchmarks.get(raw_col)
            if isinstance(bench_val, np.generic):
                bench_val = bench_val.item()
            actionable = raw_col not in NON_ACTIONABLE_FEATURES
            raw_attributions.append(
                {
                    "feature": raw_col,
                    "label": FEATURE_LABELS.get(raw_col, raw_col),
                    "customer_value": clean_val,
                    "active_base_benchmark": bench_val,
                    "shap_log_odds": round(val_shap, 4),
                    "abs_shap": round(abs(val_shap), 4),
                    "direction": "increases_risk" if val_shap > 0 else "reduces_risk",
                    "actionable": actionable,
                    "recommended_action": RETENTION_PLAYBOOK.get(raw_col) if (val_shap > 0 and actionable) else None,
                }
            )

        ranked_all = sorted(raw_attributions, key=lambda d: d["abs_shap"], reverse=True)
        risk_increasing = [d for d in ranked_all if d["shap_log_odds"] > 0][:top_n]
        risk_reducing = [d for d in ranked_all if d["shap_log_odds"] < 0][: min(5, top_n)]

        return {
            "customer_id": cid,
            "churn_probability": float(row["churn_probability"]),
            "risk_tier": str(row["risk_tier"]),
            "split": str(row["split"]),
            "top_drivers_by_magnitude": ranked_all[:top_n],
            "top_risk_increasing_drivers": risk_increasing,
            "top_risk_reducing_drivers": risk_reducing,
            "methodology_note": (
                "SHAP attributions reflect log-odds feature contributions in the logistic ranker "
                "relative to the training background sample. They represent model associations, not causal effects."
            ),
        }

    def explain_segment(
        self,
        segment_frame: pd.DataFrame,
        top_n: int = 8,
        max_sample: int = 2500,
    ) -> list[dict[str, Any]]:
        # Title: Compute segment-level SHAP churn drivers
        # Explanation: Summarize both mean absolute importance and net risk-increasing SHAP across a cohort.
        if len(segment_frame) == 0:
            return []
        sample_idx = (
            segment_frame.sample(n=max_sample, random_state=RANDOM_STATE).index
            if len(segment_frame) > max_sample
            else segment_frame.index
        )
        x_seg = self.model_features.loc[sample_idx]
        transformed = self._preprocessor.transform(x_seg)
        shap_matrix = np.asarray(self._explainer.shap_values(transformed))
        if shap_matrix.ndim == 1:
            shap_matrix = shap_matrix.reshape(1, -1)

        drivers = []
        for raw_col, idxs in self._raw_group_indices.items():
            grouped = shap_matrix[:, idxs].sum(axis=1)
            mean_signed = float(grouped.mean())
            mean_abs = float(np.abs(grouped).mean())
            pct_positive = float((grouped > 0).mean())
            actionable = raw_col not in NON_ACTIONABLE_FEATURES
            drivers.append(
                {
                    "feature": raw_col,
                    "label": FEATURE_LABELS.get(raw_col, raw_col),
                    "mean_abs_shap": round(mean_abs, 4),
                    "mean_signed_shap": round(mean_signed, 4),
                    "pct_customers_risk_increased": round(pct_positive, 4),
                    "net_direction": "increases_segment_risk" if mean_signed > 0.01 else (
                        "reduces_segment_risk" if mean_signed < -0.01 else "mixed_individual_effect"
                    ),
                    "actionable": actionable,
                    "recommended_action": RETENTION_PLAYBOOK.get(raw_col) if actionable else None,
                }
            )
        drivers.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
        return drivers[:top_n]


@lru_cache(maxsize=1)
def get_store() -> AnalyticsStore:
    # Title: Return process-wide cached AnalyticsStore singleton
    # Explanation: Avoid reloading 100k rows and refitting the SHAP explainer across requests.
    return AnalyticsStore()
