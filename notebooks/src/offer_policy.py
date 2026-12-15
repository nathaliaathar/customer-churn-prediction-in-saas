# Title: Turn the ranked list into an offer policy
# Explanation: Choose the campaign on validation data and leave the test set for the final check.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    StandardScaler,
)

CAMPAIGN_FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
DEFAULT_ASSUMPTIONS = {
    "cost_per_offer": 20.0,
    "contribution_margin": 500.0,
    "incremental_retention_rate": 0.40,
    "max_budget": 200_000.0,
    "max_capacity_fraction": 0.50,
}
RANDOM_STATE = 42


def split_customers(df):
    # Title: Lock the test customers first
    # Explanation: Cut validation from the training side so the test rows stay unseen.
    trainval, test = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["churn"]
    )
    train, validation = train_test_split(
        trainval, test_size=0.25, random_state=RANDOM_STATE, stratify=trainval["churn"]
    )
    return train, validation, test


def features_and_label(df):
    # Title: Separate the label from the habits
    # Explanation: Drop the id and churn so the pipeline only sees customer features.
    x = df.drop(columns=["churn", "customer_id"])
    y = df["churn"].to_numpy()
    return x, y


def make_preprocessor(train_df):
    # Title: Build the preprocessing steps
    # Explanation: Choose scaler groups from the training customers only.
    cats = [
        "payment_method",
        "survey_feedback_sentiment",
        "has_downloaded_content",
        "auto_renew",
        "survey_completed",
        "promotional_opt_in",
    ]
    ordinal = ["contract_type", "activity_trend"]
    numeric = [
        col
        for col in train_df.columns
        if col not in cats + ordinal + ["churn", "customer_id"]
    ]
    shape = pd.DataFrame(
        {
            "skew": train_df[numeric].skew(numeric_only=True),
            "kurtosis": train_df[numeric].kurt(numeric_only=True),
        }
    )
    shape["group"] = np.select(
        [(shape["skew"].abs() > 1) | (shape["kurtosis"] > 1), shape["kurtosis"] < 0],
        ["power", "min_max"],
        default="std",
    )
    groups = {name: list(shape.index[shape["group"] == name]) for name in ["min_max", "std", "power"]}
    impute_scale = lambda scaler: Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]
    )
    return ColumnTransformer(
        transformers=[
            ("one_hot", OneHotEncoder(drop="first", sparse_output=False), cats),
            ("contract", OrdinalEncoder(categories=[["Monthly", "Quarterly", "Annual"]]), ["contract_type"]),
            ("ordinal", OrdinalEncoder(categories=[["Declining", "Stable", "Increasing"]]), ["activity_trend"]),
            ("min_max", impute_scale(MinMaxScaler()), groups["min_max"]),
            ("stdscaler", impute_scale(StandardScaler()), groups["std"]),
            ("power_transformer", impute_scale(PowerTransformer()), groups["power"]),
        ]
    )


def candidate_models():
    # Title: List the models under comparison
    # Explanation: Keep the shipped logistic model and two alternatives for the same exam.
    return {
        "logistic_class_weight": LogisticRegression(
            C=0.1, class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000
        ),
        "logistic_unweighted": LogisticRegression(C=0.1, random_state=RANDOM_STATE, max_iter=1000),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.1,
            max_depth=3,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }


def k_for_fraction(n_customers, fraction):
    # Title: Convert a share into a headcount
    # Explanation: Round the same way as the existing top-of-list charts.
    return int(min(n_customers, max(0, round(n_customers * fraction))))


def ranked_labels(y, scores):
    # Title: Order customers by score
    # Explanation: Stable sort so tied scores do not shuffle the campaign counts.
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    return y[order], scores[order]


def campaign_at_k(y, scores, k):
    # Title: Measure one campaign headcount
    # Explanation: Report hits, misses, and rank metrics for this list length.
    y_ranked, scores_ranked = ranked_labels(y, scores)
    n_customers = len(y_ranked)
    k = int(min(n_customers, max(0, k)))
    n_positive = float(y_ranked.sum())
    prevalence = n_positive / n_customers if n_customers else np.nan
    true_positive = int(y_ranked[:k].sum()) if k else 0
    false_positive = k - true_positive
    false_negative = int(n_positive - true_positive)
    precision = true_positive / k if k else np.nan
    recall = true_positive / n_positive if n_positive else np.nan
    lift = precision / prevalence if k and prevalence else np.nan
    f1 = (2 * true_positive / (k + n_positive)) if k and n_positive else 0.0
    return {
        "customers": k,
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "lift_at_k": lift,
        "f1": f1,
        "sum_of_scores": float(scores_ranked[:k].sum()) if k else 0.0,
        "prevalence": prevalence,
    }


def campaign_table(y, scores, fractions=CAMPAIGN_FRACTIONS):
    # Title: Measure every listed campaign size
    # Explanation: Build the operational table from largest-risk customers downward.
    rows = []
    n_customers = len(np.asarray(y))
    for fraction in fractions:
        row = campaign_at_k(y, scores, k_for_fraction(n_customers, fraction))
        row["campaign"] = f"Top {fraction:.0%}"
        row["fraction"] = fraction
        rows.append(row)
    return pd.DataFrame(rows)


def expected_value_at_k(scores, k, cost, margin, retention_rate):
    # Title: Price one campaign from calibrated scores
    # Explanation: Apply the hypothetical offer cost, margin, and save rate.
    ranked = np.sort(np.asarray(scores, dtype=float))[::-1]
    k = int(min(len(ranked), max(0, k)))
    expected_churners = float(ranked[:k].sum()) if k else 0.0
    retained = expected_churners * retention_rate
    contribution = retained * margin
    total_cost = k * cost
    profit = contribution - total_cost
    roi = profit / total_cost if total_cost else np.nan
    return {
        "customers": k,
        "expected_churners": expected_churners,
        "expected_retained": retained,
        "contribution": contribution,
        "cost": total_cost,
        "profit": profit,
        "roi": roi,
    }


def break_even_retention_rate(expected_churners, customers, cost, margin):
    # Title: Find the save rate that breaks even
    # Explanation: Divide offer spend by the value of the expected churners.
    denominator = expected_churners * margin
    if customers == 0 or denominator <= 0:
        return np.nan
    return (customers * cost) / denominator


def feasible_customer_limit(n_customers, budget, cost, capacity_fraction):
    # Title: Apply the budget and the headcount cap
    # Explanation: Keep the smaller of the two limits on the scored cohort.
    by_capacity = k_for_fraction(n_customers, capacity_fraction)
    if cost <= 0:
        return by_capacity
    by_budget = int(budget // cost)
    return max(0, min(n_customers, by_capacity, by_budget))


def choose_campaign(scores, cost, margin, retention_rate, budget, capacity_fraction):
    # Title: Pick the list with the best profit
    # Explanation: Search every feasible headcount and keep zero if none pay.
    ranked = np.sort(np.asarray(scores, dtype=float))[::-1]
    limit = feasible_customer_limit(len(ranked), budget, cost, capacity_fraction)
    if limit == 0 or len(ranked) == 0:
        chosen = expected_value_at_k(ranked, 0, cost, margin, retention_rate)
        chosen["score_cutoff"] = np.nan
        chosen["fraction"] = 0.0
        return chosen
    prefix = np.cumsum(ranked[:limit])
    headcounts = np.arange(1, limit + 1)
    profit = prefix * retention_rate * margin - headcounts * cost
    best_index = int(np.flatnonzero(profit == profit.max())[0])
    best_profit = float(profit[best_index])
    if best_profit <= 0:
        chosen = expected_value_at_k(ranked, 0, cost, margin, retention_rate)
        chosen["score_cutoff"] = np.nan
        chosen["fraction"] = 0.0
        return chosen
    k = int(headcounts[best_index])
    chosen = expected_value_at_k(ranked, k, cost, margin, retention_rate)
    chosen["score_cutoff"] = float(ranked[k - 1])
    chosen["fraction"] = k / len(ranked)
    return chosen


def profit_table(scores, cost, margin, retention_rate, budget, capacity_fraction, fractions=CAMPAIGN_FRACTIONS):
    # Title: Price each listed campaign size
    # Explanation: Mark sizes the budget or the team cannot run.
    limit = feasible_customer_limit(len(scores), budget, cost, capacity_fraction)
    rows = []
    for fraction in fractions:
        k = k_for_fraction(len(scores), fraction)
        row = expected_value_at_k(scores, k, cost, margin, retention_rate)
        row["campaign"] = f"Top {fraction:.0%}"
        row["fraction"] = fraction
        row["feasible"] = k <= limit and k > 0
        row["break_even_retention_rate"] = break_even_retention_rate(
            row["expected_churners"], k, cost, margin
        )
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(scores, costs, rates, margin, budget, capacity_fraction):
    # Title: Repeat the choice under other assumptions
    # Explanation: Show how offer cost and save rate move the best list.
    rows = []
    for cost in costs:
        for rate in rates:
            chosen = choose_campaign(scores, cost, margin, rate, budget, capacity_fraction)
            rows.append(
                {
                    "cost_per_offer": cost,
                    "incremental_retention_rate": rate,
                    "customers": chosen["customers"],
                    "fraction": chosen["fraction"],
                    "profit": chosen["profit"],
                }
            )
    return pd.DataFrame(rows)


def gains_and_lift(y, scores, steps=100):
    # Title: Build the gains and lift curves
    # Explanation: Walk down the ranked list and record captured churners.
    y_ranked, _ = ranked_labels(y, scores)
    n_customers = len(y_ranked)
    n_positive = float(y_ranked.sum())
    prevalence = n_positive / n_customers
    checkpoints = np.unique(np.round(np.linspace(0, n_customers, steps + 1)).astype(int))
    captured = np.cumsum(y_ranked)
    rows = []
    for k in checkpoints:
        share = k / n_customers if n_customers else np.nan
        recall = captured[k - 1] / n_positive if k and n_positive else 0.0
        precision = captured[k - 1] / k if k else np.nan
        rows.append(
            {
                "fraction": share,
                "recall": recall,
                "lift": (precision / prevalence) if k and prevalence else np.nan,
            }
        )
    return pd.DataFrame(rows)


def two_proportion_sample_size(control_rate, treated_rate, alpha=0.05, power=0.80):
    # Title: Size a two-arm churn test
    # Explanation: Use a normal approximation for one planned drop in churn.
    from scipy.stats import norm

    if not (0 < control_rate < 1) or not (0 < treated_rate < 1):
        return np.nan
    if control_rate == treated_rate:
        return np.nan
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    variance = control_rate * (1 - control_rate) + treated_rate * (1 - treated_rate)
    n_per_arm = (z_alpha + z_power) ** 2 * variance / (control_rate - treated_rate) ** 2
    return int(np.ceil(n_per_arm))


def _records(frame):
    # Title: Convert a table for JSON
    # Explanation: Replace missing numbers so the summary file stays readable.
    copied = frame.copy()
    copied = copied.replace({np.nan: None})
    return json.loads(copied.to_json(orient="records"))


def fit_candidates(preprocessor, x_train, y_train, x_validation, y_validation):
    # Title: Compare models without the test rows
    # Explanation: Select on cross-validated average precision, then check the top 10 percent.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted = {}
    for name, estimator in candidate_models().items():
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", estimator)])
        cv_scores = cross_validate(
            pipeline, x_train, y_train, cv=cv, scoring="average_precision", n_jobs=1
        )
        pipeline.fit(x_train, y_train)
        validation_scores = pipeline.predict_proba(x_validation)[:, 1]
        at_ten = campaign_at_k(y_validation, validation_scores, k_for_fraction(len(y_validation), 0.10))
        rows.append(
            {
                "model": name,
                "cv_average_precision_mean": float(cv_scores["test_score"].mean()),
                "cv_average_precision_std": float(cv_scores["test_score"].std()),
                "validation_average_precision": float(average_precision_score(y_validation, validation_scores)),
                "validation_precision_at_10": at_ten["precision_at_k"],
                "validation_recall_at_10": at_ten["recall_at_k"],
                "validation_lift_at_10": at_ten["lift_at_k"],
                "validation_f1_at_10": at_ten["f1"],
                "validation_brier": float(brier_score_loss(y_validation, validation_scores)),
            }
        )
        fitted[name] = pipeline
    comparison = pd.DataFrame(rows).sort_values("cv_average_precision_mean", ascending=False)
    selected_name = comparison.iloc[0]["model"]
    budget_name = comparison.sort_values("validation_precision_at_10", ascending=False).iloc[0]["model"]
    return comparison, selected_name, budget_name, fitted[selected_name]


def choose_calibrator(pipeline, x_train, y_train, x_validation, y_validation):
    # Title: Calibrate scores on the training customers
    # Explanation: Pick the calibrator with the better validation Brier score.
    raw = pipeline.predict_proba(x_validation)[:, 1]
    raw_brier = float(brier_score_loss(y_validation, raw))
    fitted = {}
    brier = {}
    for method in ("sigmoid", "isotonic"):
        calibrator = CalibratedClassifierCV(estimator=clone(pipeline), method=method, cv=5)
        calibrator.fit(x_train, y_train)
        probabilities = calibrator.predict_proba(x_validation)[:, 1]
        fitted[method] = calibrator
        brier[method] = float(brier_score_loss(y_validation, probabilities))
    method = min(brier, key=brier.get)
    return fitted[method], method, raw, raw_brier, brier


def reliability_table(y, scores, n_bins=8):
    # Title: Compare predicted risk with observed churn
    # Explanation: Bin the validation scores and record the churn rate in each bin.
    fraction_positive, mean_predicted = calibration_curve(y, scores, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_predicted, "fraction_positive": fraction_positive})


def run_policy(df, assumptions=None):
    # Title: Fit, calibrate, and price the offer
    # Explanation: Select on training folds, choose the list on validation, then score the test once.
    assumptions = dict(DEFAULT_ASSUMPTIONS if assumptions is None else assumptions)
    train, validation, test = split_customers(df)
    x_train, y_train = features_and_label(train)
    x_validation, y_validation = features_and_label(validation)
    x_test, y_test = features_and_label(test)
    preprocessor = make_preprocessor(train)
    comparison, selected_name, budget_name, selected_pipeline = fit_candidates(
        preprocessor, x_train, y_train, x_validation, y_validation
    )
    calibrator, method, raw_validation, raw_brier, brier = choose_calibrator(
        selected_pipeline, x_train, y_train, x_validation, y_validation
    )
    calibrated_validation = calibrator.predict_proba(x_validation)[:, 1]
    calibrated_test = calibrator.predict_proba(x_test)[:, 1]
    raw_test = selected_pipeline.predict_proba(x_test)[:, 1]
    chosen = choose_campaign(calibrated_validation, **_assumption_args(assumptions))
    f1_fraction = _fraction_with_best_f1(y_validation, calibrated_validation)
    validation_campaign = campaign_table(y_validation, calibrated_validation)
    test_campaign = campaign_table(y_test, calibrated_test)
    validation_profit = profit_table(calibrated_validation, **_assumption_args(assumptions))
    validation_at_policy = _cohort_at_fraction(
        y_validation, calibrated_validation, chosen["fraction"], assumptions
    )
    test_at_policy = _cohort_at_fraction(y_test, calibrated_test, chosen["fraction"], assumptions)
    experiment = _experiment_design(y_validation, calibrated_validation, chosen["customers"])
    summary = {
        "assumptions_are_hypothetical": True,
        "split": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "random_state": RANDOM_STATE,
            "test_fraction": 0.3,
            "validation_fraction_of_trainval": 0.25,
        },
        "selected_model": selected_name,
        "selection_metric": "cv_average_precision_mean",
        "average_precision_winner": selected_name,
        "precision_at_10_winner": budget_name,
        "same_winner_on_average_precision_and_top_10": bool(selected_name == budget_name),
        "calibration_method": method,
        "brier_uncalibrated_validation": raw_brier,
        "brier_calibrated_validation": brier[method],
        "brier_by_method_validation": brier,
        "brier_calibrated_test": float(brier_score_loss(y_test, calibrated_test)),
        "average_precision_selected_cv": float(
            comparison.loc[comparison["model"] == selected_name, "cv_average_precision_mean"].iloc[0]
        ),
        "average_precision_calibrated_validation": float(
            average_precision_score(y_validation, calibrated_validation)
        ),
        "average_precision_calibrated_test": float(average_precision_score(y_test, calibrated_test)),
        "prevalence_validation": float(y_validation.mean()),
        "prevalence_test": float(y_test.mean()),
        "assumptions": assumptions,
        "recommended_on_validation": _json_ready(chosen),
        "validation_at_policy": validation_at_policy,
        "f1_preferred_fraction_on_validation": f1_fraction,
        "test_at_validation_policy": test_at_policy,
        "experiment": experiment,
        "models": _records(comparison),
    }
    scores = {
        "validation": pd.DataFrame(
            {"y": y_validation, "p_raw": raw_validation, "p_calibrated": calibrated_validation}
        ),
        "test": pd.DataFrame({"y": y_test, "p_raw": raw_test, "p_calibrated": calibrated_test}),
    }
    tables = {
        "comparison": comparison,
        "campaign_validation": validation_campaign,
        "campaign_test": test_campaign,
        "profit_validation": validation_profit,
        "reliability_uncalibrated": reliability_table(y_validation, raw_validation),
        "reliability_calibrated": reliability_table(y_validation, calibrated_validation),
    }
    return summary, scores, tables, calibrator


def _assumption_args(assumptions):
    # Title: Map assumption names to function arguments
    # Explanation: Keep the slider names separate from the pricing function.
    return {
        "cost": assumptions["cost_per_offer"],
        "margin": assumptions["contribution_margin"],
        "retention_rate": assumptions["incremental_retention_rate"],
        "budget": assumptions["max_budget"],
        "capacity_fraction": assumptions["max_capacity_fraction"],
    }


def _fraction_with_best_f1(y, scores):
    # Title: Record the list length F1 prefers
    # Explanation: Show that the F1 peak need not be the profit peak.
    table = campaign_table(y, scores)
    return float(table.loc[table["f1"].idxmax(), "fraction"])


def _cohort_at_fraction(y, scores, fraction, assumptions):
    # Title: Apply the frozen list share to new customers
    # Explanation: Score that share once and price it with the same assumptions.
    k = k_for_fraction(len(y), fraction)
    observed = campaign_at_k(y, scores, k)
    priced = expected_value_at_k(
        scores,
        k,
        assumptions["cost_per_offer"],
        assumptions["contribution_margin"],
        assumptions["incremental_retention_rate"],
    )
    priced["fraction"] = fraction
    priced["true_positives"] = observed["true_positives"]
    priced["false_positives"] = observed["false_positives"]
    priced["false_negatives"] = observed["false_negatives"]
    priced["precision_at_k"] = observed["precision_at_k"]
    priced["recall_at_k"] = observed["recall_at_k"]
    priced["lift_at_k"] = observed["lift_at_k"]
    priced["f1"] = observed["f1"]
    return _json_ready(priced)


def _experiment_design(y, scores, customers):
    # Title: Draft the offer experiment
    # Explanation: Power a churn-rate test in the band the policy would target.
    y = np.asarray(y)
    if customers <= 0:
        control_rate = float(y.mean())
    else:
        control_rate = float(campaign_at_k(y, scores, customers)["precision_at_k"])
    detectable_drop = 0.02
    treated_rate = max(control_rate - detectable_drop, 0.001)
    per_arm = two_proportion_sample_size(control_rate, treated_rate)
    hypothetical_drop = control_rate * 0.40
    hypothetical_treated = max(control_rate - hypothetical_drop, 0.001)
    return {
        "hypothesis": "A one-month-free offer lowers churn versus no offer in the targeted score band.",
        "primary_kpi": "Churn rate during the outcome window.",
        "secondary_kpis": [
            "Incremental profit per targeted customer",
            "Offer redemption",
            "Complaints after the offer",
        ],
        "control_rate_observed_in_targeted_band": control_rate,
        "planned_absolute_drop": detectable_drop,
        "alpha": 0.05,
        "power": 0.80,
        "customers_per_arm": per_arm,
        "customers_per_arm_if_save_rate_were_40_percent": two_proportion_sample_size(
            control_rate, hypothetical_treated
        ),
        "randomization": "50/50 inside the targeted band, stratified by score decile.",
        "outcome_window": "A future window, such as 60 days. This dataset is a snapshot and does not contain that window.",
        "not_estimated_here": "No treatment was randomized, so no uplift or incremental save rate is reported.",
    }


def _json_ready(payload):
    # Title: Make one result JSON safe
    # Explanation: Turn numpy numbers into plain floats and nulls.
    ready = {}
    for key, value in payload.items():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            ready[key] = None
        elif isinstance(value, (np.floating, float)):
            ready[key] = float(value)
        elif isinstance(value, (np.integer, int)):
            ready[key] = int(value)
        else:
            ready[key] = value
    return ready


def save_artifacts(summary, scores, tables, reports_dir):
    # Title: Write the decision artifacts
    # Explanation: Save tables and scores so the app does not refit the model.
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    scores["validation"].to_parquet(reports_dir / "scores_validation.parquet", index=False)
    scores["test"].to_parquet(reports_dir / "scores_test.parquet", index=False)
    tables["comparison"].to_csv(reports_dir / "model_comparison.csv", index=False)
    tables["campaign_validation"].to_csv(reports_dir / "campaign_validation.csv", index=False)
    tables["campaign_test"].to_csv(reports_dir / "campaign_test.csv", index=False)
    tables["profit_validation"].to_csv(reports_dir / "profit_validation.csv", index=False)
    tables["reliability_uncalibrated"].to_csv(reports_dir / "reliability_uncalibrated.csv", index=False)
    tables["reliability_calibrated"].to_csv(reports_dir / "reliability_calibrated.csv", index=False)
    (reports_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def save_default_charts(scores, tables, images_dir):
    # Title: Save the default decision charts
    # Explanation: Write the validation pictures the README shows for the starting assumptions.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    curve = gains_and_lift(scores["validation"]["y"], scores["validation"]["p_calibrated"])
    _save(images_dir / "offer_calibration.png", chart_reliability(
        tables["reliability_uncalibrated"], tables["reliability_calibrated"]
    ))
    _save(images_dir / "offer_gains_lift.png", chart_gains_lift(curve))
    _save(images_dir / "offer_profit.png", chart_profit(tables["profit_validation"]))
    plt.close("all")


def chart_reliability(uncalibrated, calibrated):
    # Title: Draw the calibration curve
    # Explanation: Compare raw scores with calibrated scores against the diagonal.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    fig.patch.set_facecolor("#f7f6f2")
    ax.plot([0, 1], [0, 1], color="#6b6860", linewidth=1, linestyle="--", label="Matches observed churn")
    ax.plot(uncalibrated["mean_predicted"], uncalibrated["fraction_positive"], color="#2a52a0", label="Raw score")
    ax.plot(calibrated["mean_predicted"], calibrated["fraction_positive"], color="#e05c2a", label="Calibrated score")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Validation calibration", loc="left")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def chart_gains_lift(curve):
    # Title: Draw gains and lift
    # Explanation: Show how much of the churn a growing list captures.
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    axes[0].plot(curve["fraction"] * 100, curve["recall"] * 100, color="#e05c2a", label="Ranked list")
    axes[0].plot([0, 100], [0, 100], color="#6b6860", linestyle="--", label="Random list")
    axes[0].set_xlabel("Customers targeted, percent")
    axes[0].set_ylabel("Churners captured, percent")
    axes[0].set_title("Cumulative gains", loc="left")
    axes[1].plot(curve["fraction"] * 100, curve["lift"], color="#2a52a0")
    axes[1].axhline(1, color="#6b6860", linestyle="--")
    axes[1].set_xlabel("Customers targeted, percent")
    axes[1].set_ylabel("Lift versus the base rate")
    axes[1].set_title("Lift", loc="left")
    axes[0].legend(frameon=False)
    for ax in axes:
        _style_ax(ax)
    fig.tight_layout()
    return fig


def chart_profit(profit_frame):
    # Title: Draw cost against contribution
    # Explanation: Compare hypothetical offer spend with the value of saved customers.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    x = np.arange(len(profit_frame))
    width = 0.36
    ax.bar(x - width / 2, profit_frame["contribution"], width, color="#2a52a0", label="Expected contribution")
    ax.bar(x + width / 2, profit_frame["cost"], width, color="#e05c2a", label="Campaign cost")
    ax.axhline(0, color="#1a1916", linewidth=0.8)
    ax.set_xticks(x, profit_frame["campaign"], rotation=15, ha="right")
    ax.set_ylabel("Dollars, hypothetical")
    ax.set_title("Cost and contribution by campaign size", loc="left")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def chart_break_even(profit_frame, assumed_rate):
    # Title: Draw the break-even save rate
    # Explanation: Mark the assumed save rate against the rate each list needs.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    fig.patch.set_facecolor("#f7f6f2")
    rates = profit_frame["break_even_retention_rate"] * 100
    ax.bar(profit_frame["campaign"], rates, color="#2a52a0")
    ax.axhline(assumed_rate * 100, color="#e05c2a", linestyle="--", label=f"Assumed save rate {assumed_rate:.0%}")
    ax.set_ylabel("Save rate needed to break even, percent")
    ax.set_title("Break-even retention effectiveness", loc="left")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def chart_sensitivity(frame):
    # Title: Draw profit across assumptions
    # Explanation: Color hypothetical profit by offer cost and save rate.
    import matplotlib.pyplot as plt

    pivot = frame.pivot(index="incremental_retention_rate", columns="cost_per_offer", values="profit")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#f7f6f2")
    image = ax.imshow(pivot.to_numpy(), cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), [f"${int(c)}" for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), [f"{r:.0%}" for r in pivot.index])
    ax.set_xlabel("Offer cost")
    ax.set_ylabel("Assumed save rate")
    ax.set_title("Best-list profit under other assumptions", loc="left")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.to_numpy()[i, j]:,.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _style_ax(ax):
    # Title: Style one chart
    # Explanation: Use the same ink and cream colors as the story app.
    ax.set_facecolor("#ffffff")
    ax.tick_params(colors="#1a1916", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#e2e0d8")
    ax.spines["bottom"].set_color("#e2e0d8")
    ax.title.set_color("#1a1916")


def _save(path, fig):
    # Title: Write one chart file
    # Explanation: Save a tight image for the README.
    fig.savefig(path, dpi=140, bbox_inches="tight")


def main():
    # Title: Build the offer-policy artifacts
    # Explanation: Read the treated customers and write the validation and test outputs.
    from src.config import IMAGES_DIR, REPORTS_DIR, TREATED_DATA

    df = pd.read_parquet(TREATED_DATA)
    summary, scores, tables, _ = run_policy(df)
    save_artifacts(summary, scores, tables, REPORTS_DIR / "decision")
    save_default_charts(scores, tables, IMAGES_DIR)
    print(json.dumps({k: summary[k] for k in (
        "selected_model",
        "precision_at_10_winner",
        "same_winner_on_average_precision_and_top_10",
        "calibration_method",
        "brier_uncalibrated_validation",
        "brier_calibrated_validation",
        "brier_calibrated_test",
        "average_precision_selected_cv",
        "average_precision_calibrated_test",
        "recommended_on_validation",
        "f1_preferred_fraction_on_validation",
        "test_at_validation_policy",
        "experiment",
    )}, indent=2))


if __name__ == "__main__":
    main()
