"""Train one retention policy without looking at the test labels.

The split is random and stratified because this snapshot has no churn date.
The same random split has already been inspected in earlier iterations, so
the test numbers are a final check, not a new external cohort.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import PROJECT_DIR, RAW_DATA, RANDOM_STATE
from src.decisions import (
    apply_frozen_policy,
    incremental_value,
    probability_order,
    profit_along_order,
)
from src.features import (
    ENGINEERED,
    EXCLUSION_REASONS,
    NOMINAL,
    SUSPICIOUS,
    TARGET,
    IDENTIFIER,
    prepare_frame,
)
from src.monitoring import population_stability_index
from src.offer_policy import (
    CAMPAIGN_FRACTIONS,
    campaign_table,
    choose_campaign,
    split_customers,
    two_proportion_sample_size,
)

OPERATIONAL_FRACTIONS = (0.01, 0.02, *CAMPAIGN_FRACTIONS)
POLICY = {
    "offer_cost": 20.0,
    "contribution_rate": 0.70,
    "incremental_retention_rate": 0.40,
    "max_budget": 200_000.0,
    "max_capacity_fraction": 0.50,
    "constant_margin": 500.0,
}
N_BOOTSTRAP = 300


class BalancedXGB(XGBClassifier):
    """Set the positive-class weight from the rows this fit actually sees."""

    def fit(self, X, y, **kwargs):
        labels = np.asarray(y)
        positive = max(int((labels == 1).sum()), 1)
        negative = int((labels == 0).sum())
        self.set_params(scale_pos_weight=negative / positive)
        return super().fit(X, y, **kwargs)


def load_raw(path=None):
    """Read the original snapshot. The treated parquet is not the starting point."""
    frame = pd.read_csv(RAW_DATA if path is None else path)
    if TARGET not in frame.columns:
        raise ValueError("The training file needs a churn column.")
    before = len(frame)
    frame = frame.dropna(subset=[TARGET]).drop_duplicates(IDENTIFIER)
    frame[TARGET] = frame[TARGET].astype(int)
    return frame, {"rows_read": before, "rows_kept": int(len(frame))}


def association_table(frame):
    """Contingency chi-square on this frame only. It does not drop columns."""
    rows = []
    columns = [column for column in (*NOMINAL, "contract_type", "activity_trend") if column in frame.columns]
    tests = len(columns)
    for column in columns:
        table = pd.crosstab(frame[column].astype("string").fillna("missing"), frame[TARGET])
        chi2, p_value, _, _ = chi2_contingency(table)
        counts = table.to_numpy()
        n_rows, n_cols = counts.shape
        n = counts.sum()
        cramer = float(np.sqrt(chi2 / (n * (min(n_rows, n_cols) - 1)))) if n and min(n_rows, n_cols) > 1 else np.nan
        rows.append(
            {
                "feature": column,
                "chi2": float(chi2),
                "p_value": float(p_value),
                "p_bonferroni": float(min(p_value * tests, 1.0)),
                "cramers_v": cramer,
                "levels": int(n_rows),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value")


def model_zoo(smoke=False):
    """Candidates compared on the same folds. Dummies are baselines, not contenders."""
    zoo = {
        "dummy_prior": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
        "logistic": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "logistic_class_weight": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
    }
    if smoke:
        return zoo
    zoo["random_forest"] = RandomForestClassifier(
        n_estimators=80,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    zoo["hist_gradient_boosting"] = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.1,
        max_depth=3,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    from lightgbm import LGBMClassifier

    zoo["lightgbm"] = LGBMClassifier(
        n_estimators=80,
        learning_rate=0.1,
        num_leaves=31,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        verbosity=-1,
    )
    zoo["xgboost"] = BalancedXGB(
        n_estimators=80,
        learning_rate=0.1,
        max_depth=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="logloss",
    )
    return zoo


def _pipeline(estimator):
    from src.features import SnapshotPreprocessor

    return Pipeline([("preprocessor", SnapshotPreprocessor()), ("classifier", estimator)])


def compare_models(x_train, y_train, names, n_splits):
    """Cross-validated average precision. The same folds are reused for every name."""
    zoo = model_zoo(smoke=False)
    zoo.update(model_zoo(smoke=True))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name in names:
        estimator = zoo[name]
        started = time.perf_counter()
        scores = cross_validate(
            _pipeline(estimator),
            x_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "model": name,
                "cv_average_precision_mean": float(scores["test_score"].mean()),
                "cv_average_precision_std": float(scores["test_score"].std(ddof=1)) if n_splits > 1 else 0.0,
                "cv_seconds": elapsed,
            }
        )
        print(f"  {name}: {rows[-1]['cv_average_precision_mean']:.4f} ± {rows[-1]['cv_average_precision_std']:.4f}", flush=True)
    return pd.DataFrame(rows).sort_values("cv_average_precision_mean", ascending=False)


def select_model(comparison):
    """Keep logistic regression when a complex lead sits inside its own fold noise."""
    ranked = comparison.loc[comparison["model"] != "dummy_prior"].reset_index(drop=True)
    winner = ranked.iloc[0]
    if len(ranked) == 1:
        return winner["model"], "Only one contender was fit."
    simple_names = {"logistic", "logistic_class_weight"}
    simple = ranked.loc[ranked["model"].isin(simple_names)]
    if len(simple) and winner["model"] not in simple_names:
        best_simple = simple.iloc[0]
        gap = float(winner["cv_average_precision_mean"] - best_simple["cv_average_precision_mean"])
        if gap < float(winner["cv_average_precision_std"]):
            return (
                best_simple["model"],
                "A more complex model has the higher point estimate, but the lead is inside its fold standard deviation. Logistic regression is selected.",
            )
    return winner["model"], "Highest cross-validated average precision, and the lead over logistic regression clears one fold standard deviation."


def choose_feature_set(x_source, y_train, estimator, n_splits):
    """Ablate suspicious and engineered columns with the leading estimator."""
    sets = {}
    for name in ("base", "no_cancellation", "engineered", "safer_engineered", "no_survey"):
        frame, _ = prepare_frame(x_source, name)
        x_train = frame.drop(columns=[TARGET])
        print(f"  feature set {name}", flush=True)
        table = compare_models(x_train, y_train, [estimator], n_splits)
        sets[name] = table.iloc[0]
    base = sets["base"]
    chosen = "base"
    reason = "The base columns are the reference."
    drop = float(base["cv_average_precision_mean"] - sets["no_cancellation"]["cv_average_precision_mean"])
    if drop < float(base["cv_average_precision_std"]):
        chosen = "no_cancellation"
        reason = (
            "cancellation_page_visits has no timestamp. Dropping it costs less than one fold "
            "standard deviation of average precision, so the ambiguous column stays out."
        )
    else:
        reason = (
            "Dropping cancellation_page_visits costs more than the fold noise, so it stays. "
            "The file still does not say whether the visit happened before the cancellation decision."
        )
    engineered_name = "safer_engineered" if chosen == "no_cancellation" else "engineered"
    gain = float(sets[engineered_name]["cv_average_precision_mean"] - sets[chosen]["cv_average_precision_mean"])
    if gain > float(sets[chosen]["cv_average_precision_std"]):
        chosen = engineered_name
        reason += " Missing-NPS and support-friction columns clear that same bar, so they stay in."
    else:
        reason += " The engineered columns do not clear one fold standard deviation, so they stay out."
    table = pd.DataFrame([{**row.to_dict(), "feature_set": name} for name, row in sets.items()])
    return chosen, reason, table


def nested_check(x_train, y_train, names, n_splits):
    """Outer score after the inner loop picks a model. The shortlist is pre-specified here."""
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    outer_scores = []
    winners = []
    for train_index, test_index in outer.split(x_train, y_train):
        inner_x = x_train.iloc[train_index]
        inner_y = y_train[train_index]
        table = compare_models(inner_x, inner_y, names, n_splits=2)
        winner, _ = select_model(table)
        pipeline = _pipeline(clone(model_zoo()[winner]))
        pipeline.fit(inner_x, inner_y)
        held = x_train.iloc[test_index]
        held_y = y_train[test_index]
        probabilities = pipeline.predict_proba(held)[:, 1]
        outer_scores.append(float(average_precision_score(held_y, probabilities)))
        winners.append(winner)
    return {"outer_average_precision": outer_scores, "selected_inside_folds": winners}


def _search_space(name):
    if name == "hist_gradient_boosting":
        return {"classifier__max_iter": [40, 80, 120], "classifier__learning_rate": [0.05, 0.1], "classifier__max_depth": [2, 3]}
    if name == "lightgbm":
        return {"classifier__n_estimators": [40, 80, 120], "classifier__learning_rate": [0.05, 0.1], "classifier__num_leaves": [15, 31]}
    if name == "xgboost":
        return {"classifier__n_estimators": [40, 80, 120], "classifier__learning_rate": [0.05, 0.1], "classifier__max_depth": [2, 3]}
    if name == "random_forest":
        return {"classifier__max_depth": [6, 8, 12], "classifier__min_samples_leaf": [10, 20, 40]}
    if name.startswith("logistic"):
        return {"classifier__C": [0.1, 1.0, 10.0]}
    return {}


def maybe_tune(name, x_train, y_train, n_splits, baseline_mean, baseline_std):
    """A short random search. Keep the baseline when the search does not clear it."""
    space = _search_space(name)
    if not space:
        return model_zoo()[name], {"searched": False, "kept": "baseline"}
    search = RandomizedSearchCV(
        _pipeline(clone(model_zoo()[name])),
        space,
        n_iter=min(5, int(np.prod([len(values) for values in space.values()]))),
        cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        scoring="average_precision",
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
    )
    search.fit(x_train, y_train)
    tuned = float(search.best_score_)
    if tuned <= baseline_mean + baseline_std:
        return model_zoo()[name], {
            "searched": True,
            "kept": "baseline",
            "best_score": tuned,
            "best_params": search.best_params_,
            "reason": "The search lead does not clear one fold standard deviation of the baseline.",
        }
    estimator = clone(model_zoo()[name])
    params = {key.split("__", 1)[1]: value for key, value in search.best_params_.items()}
    estimator.set_params(**params)
    return estimator, {"searched": True, "kept": "search", "best_score": tuned, "best_params": search.best_params_}


def calibrate(pipeline, x_train, y_train, x_validation, y_validation):
    """Choose sigmoid or isotonic by validation Brier score. The test set is not used."""
    raw = pipeline.predict_proba(x_validation)[:, 1]
    fitted = {}
    scores = {}
    for method in ("sigmoid", "isotonic"):
        calibrator = CalibratedClassifierCV(estimator=clone(pipeline), method=method, cv=3)
        calibrator.fit(x_train, y_train)
        probabilities = calibrator.predict_proba(x_validation)[:, 1]
        fitted[method] = calibrator
        scores[method] = {
            "brier": float(brier_score_loss(y_validation, probabilities)),
            "log_loss": float(log_loss(y_validation, probabilities)),
        }
    method = min(scores, key=lambda name: scores[name]["brier"])
    return fitted[method], method, raw, scores


def bootstrap_average_precision(y, first, second=None, n_boot=N_BOOTSTRAP):
    """Percentile interval. Paired when a second score vector is passed."""
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y)
    first = np.asarray(first)
    n = len(y)
    solo, paired = [], []
    for _ in range(n_boot):
        index = rng.integers(0, n, n)
        if len(np.unique(y[index])) < 2:
            continue
        solo.append(average_precision_score(y[index], first[index]))
        if second is not None:
            paired.append(solo[-1] - average_precision_score(y[index], np.asarray(second)[index]))
    solo = np.asarray(solo)
    report = {
        "mean": float(solo.mean()),
        "low": float(np.quantile(solo, 0.025)),
        "high": float(np.quantile(solo, 0.975)),
        "draws": int(len(solo)),
    }
    if second is not None and paired:
        paired = np.asarray(paired)
        report["paired_difference_mean"] = float(paired.mean())
        report["paired_difference_low"] = float(np.quantile(paired, 0.025))
        report["paired_difference_high"] = float(np.quantile(paired, 0.975))
    return report


def imbalance_block(x_train, y_train, n_splits):
    """Resampling sits inside the pipeline, after the preprocessor and inside each fold."""
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    from src.features import SnapshotPreprocessor

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    logistic = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    samplers = {
        "class_weight": None,
        "random_undersample": RandomUnderSampler(random_state=RANDOM_STATE),
        "random_oversample": RandomOverSampler(random_state=RANDOM_STATE),
        "smote": SMOTE(random_state=RANDOM_STATE),
    }
    rows = []
    for name, sampler in samplers.items():
        classifier = clone(logistic)
        if name == "class_weight":
            classifier.set_params(class_weight="balanced")
            pipeline = Pipeline([("preprocessor", SnapshotPreprocessor()), ("classifier", classifier)])
        else:
            pipeline = ImbPipeline(
                [
                    ("preprocessor", SnapshotPreprocessor()),
                    ("sampler", sampler),
                    ("classifier", classifier),
                ]
            )
        try:
            scores = cross_validate(pipeline, x_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
            rows.append(
                {
                    "strategy": name,
                    "cv_average_precision_mean": float(scores["test_score"].mean()),
                    "cv_average_precision_std": float(scores["test_score"].std(ddof=1)),
                }
            )
        except ValueError as exc:
            rows.append({"strategy": name, "cv_average_precision_mean": None, "error": str(exc)})
        print(f"  imbalance {name}", flush=True)
    return pd.DataFrame(rows)


def freeze_policy(probabilities, monthly_charges):
    """Pick the ranking rule on this cohort's scores and prices, never on a later label."""
    values = incremental_value(
        probabilities,
        monthly_charges,
        POLICY["incremental_retention_rate"],
        POLICY["contribution_rate"],
        POLICY["offer_cost"],
    )
    value_order = np.argsort(-values, kind="mergesort")
    by_value = profit_along_order(values, value_order, POLICY["offer_cost"], POLICY["max_budget"], POLICY["max_capacity_fraction"])
    by_probability = profit_along_order(
        values,
        probability_order(probabilities),
        POLICY["offer_cost"],
        POLICY["max_budget"],
        POLICY["max_capacity_fraction"],
    )
    rank_by = "expected_value" if by_value["profit"] >= by_probability["profit"] else "probability"
    chosen = by_value if rank_by == "expected_value" else by_probability
    cutoff = 0.0 if rank_by == "expected_value" else float("nan")
    if rank_by == "probability" and chosen["customers"]:
        order = probability_order(probabilities)
        cutoff = float(np.asarray(probabilities)[order][chosen["customers"] - 1])
    policy = {
        **POLICY,
        "rank_by": rank_by,
        "cutoff": cutoff if rank_by == "probability" else 0.0,
        "validation_customers": int(chosen["customers"]),
        "validation_expected_profit": float(chosen["profit"]),
        "probability_rank_profit": float(by_probability["profit"]),
        "value_rank_profit": float(by_value["profit"]),
    }
    constant = choose_campaign(
        probabilities,
        POLICY["offer_cost"],
        POLICY["constant_margin"],
        POLICY["incremental_retention_rate"],
        POLICY["max_budget"],
        POLICY["max_capacity_fraction"],
    )
    return policy, constant


def run_study(smoke=False, output_dir=None):
    """Fit the study and write artifacts. Test labels are read only in the last block."""
    print("Loading raw snapshot", flush=True)
    raw, load_info = load_raw()
    gap_frame, revenue_gap = prepare_frame(raw, "base")
    train, validation, test = split_customers(gap_frame)
    associations = association_table(raw.loc[train.index])
    y_train = train[TARGET].to_numpy()
    n_splits = 2 if smoke else 3
    names = ["dummy_prior", "logistic", "logistic_class_weight"] if smoke else list(model_zoo().keys())
    print("Model comparison on the base columns", flush=True)
    base_x = train.drop(columns=[TARGET])
    comparison = compare_models(base_x, y_train, names, n_splits)
    provisional, _ = select_model(comparison)
    print("Feature-set ablation", flush=True)
    feature_set, feature_reason, ablation = choose_feature_set(raw.loc[train.index], y_train, provisional, n_splits)
    locked, _ = prepare_frame(raw, feature_set)
    train = locked.loc[train.index]
    validation = locked.loc[validation.index]
    test = locked.loc[test.index]
    x_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].to_numpy()
    print("Re-score on the locked columns", flush=True)
    contenders = [provisional]
    runner_up = comparison.loc[comparison["model"] != provisional, "model"]
    runner_up = [name for name in runner_up if name != "dummy_prior"][:2]
    if feature_set != "base":
        comparison = compare_models(x_train, y_train, list(dict.fromkeys([*contenders, *runner_up, "dummy_prior"])), n_splits)
    selected, selection_reason = select_model(comparison)
    selected_row = comparison.loc[comparison["model"] == selected].iloc[0]
    print(f"Selected {selected}", flush=True)
    estimator, search_report = (
        (model_zoo(smoke)[selected], {"searched": False, "kept": "baseline"})
        if smoke
        else maybe_tune(
            selected,
            x_train,
            y_train,
            n_splits,
            float(selected_row["cv_average_precision_mean"]),
            float(selected_row["cv_average_precision_std"]),
        )
    )
    pipeline = _pipeline(estimator)
    fit_started = time.perf_counter()
    pipeline.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    x_validation = validation.drop(columns=[TARGET])
    y_validation = validation[TARGET].to_numpy()
    score_started = time.perf_counter()
    raw_validation = pipeline.predict_proba(x_validation)[:, 1]
    score_seconds = time.perf_counter() - score_started
    calibrator, calibration_method, _, calibration_scores = calibrate(
        pipeline, x_train, y_train, x_validation, y_validation
    )
    validation_probability = calibrator.predict_proba(x_validation)[:, 1]
    runner_name = comparison.loc[comparison["model"] != selected].iloc[0]["model"] if len(comparison) > 1 else None
    runner_probability = None
    if runner_name and runner_name != "dummy_prior":
        runner = _pipeline(clone(model_zoo(smoke)[runner_name] if smoke else model_zoo()[runner_name]))
        runner.fit(x_train, y_train)
        runner_probability = runner.predict_proba(x_validation)[:, 1]
    bootstrap = bootstrap_average_precision(y_validation, validation_probability, runner_probability)
    policy, constant_scenario = freeze_policy(validation_probability, validation["monthly_charges"].to_numpy())
    selected_validation, validation_profit = apply_frozen_policy(
        validation_probability, validation["monthly_charges"].to_numpy(), policy
    )
    validation_campaign = campaign_table(y_validation, validation_probability, OPERATIONAL_FRACTIONS)
    nested_names = list(dict.fromkeys([selected, "logistic_class_weight", "hist_gradient_boosting"]))
    nested = None if smoke else nested_check(x_train, y_train, nested_names, n_splits)
    imbalance = None if smoke else imbalance_block(x_train, y_train, n_splits)
    monitoring = {
        "label": "simulated",
        "feature": "last_login_days_ago",
        "shift": "added 30 days on a copy of the training column",
        "psi": None
        if "last_login_days_ago" not in x_train.columns
        else population_stability_index(
            x_train["last_login_days_ago"], x_train["last_login_days_ago"] + 30
        ),
        "note": "This is not observed production drift.",
    }
    explanations = {"status": "skipped in smoke"} if smoke else _safe_explain(pipeline, validation, validation_probability)
    # The test block is the first use of test labels.
    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].to_numpy()
    test_probability = calibrator.predict_proba(x_test)[:, 1]
    selected_test, test_profit = apply_frozen_policy(test_probability, test["monthly_charges"].to_numpy(), policy)
    test_campaign = campaign_table(y_test, test_probability, OPERATIONAL_FRACTIONS)
    test_bootstrap = bootstrap_average_precision(y_test, test_probability)
    control = float(y_validation[selected_validation].mean()) if selected_validation.any() else float(y_validation.mean())
    sample_size = two_proportion_sample_size(control, max(control - 0.02, 0.001))
    summary = {
        "load": load_info,
        "revenue_identity_max_gap": revenue_gap,
        "exclusions": EXCLUSION_REASONS,
        "feature_set": feature_set,
        "feature_reason": feature_reason,
        "engineered_candidates": ENGINEERED,
        "suspicious_features": SUSPICIOUS,
        "selected_model": selected,
        "selection_reason": selection_reason,
        "search": search_report,
        "fit_seconds": fit_seconds,
        "validation_score_seconds": score_seconds,
        "calibration_method": calibration_method,
        "calibration_validation": calibration_scores,
        "uncalibrated_validation_brier": float(brier_score_loss(y_validation, raw_validation)),
        "validation_average_precision": float(average_precision_score(y_validation, validation_probability)),
        "validation_roc_auc": float(roc_auc_score(y_validation, validation_probability)),
        "validation_bootstrap_average_precision": bootstrap,
        "policy": {key: value for key, value in policy.items()},
        "constant_margin_scenario": {key: (None if isinstance(value, float) and np.isnan(value) else value) for key, value in constant_scenario.items() if key != "order"},
        "validation_policy_profit": validation_profit,
        "test_average_precision": float(average_precision_score(y_test, test_probability)),
        "test_roc_auc": float(roc_auc_score(y_test, test_probability)),
        "test_brier": float(brier_score_loss(y_test, test_probability)),
        "test_log_loss": float(log_loss(y_test, test_probability)),
        "test_bootstrap_average_precision": test_bootstrap,
        "test_policy_customers": int(selected_test.sum()),
        "test_policy_expected_profit": test_profit,
        "test_policy_observed_churners": int(y_test[selected_test].sum()) if selected_test.any() else 0,
        "experiment": {
            "control_rate_in_validation_target": control,
            "absolute_drop": 0.02,
            "per_arm": sample_size,
            "validation_targeted_customers": int(selected_validation.sum()),
            "completed": False,
        },
        "monitoring": monitoring,
        "nested": nested,
        "limitations": [
            "No churn date, so the split is random and stratified. It is not temporal validation.",
            "This test split was already inspected in earlier iterations. It is not an external cohort.",
            "The 40 percent retention rate, 70 percent contribution share, $20 offer cost, and $500 flat margin are assumptions.",
            "SHAP describes the uncalibrated ranker. It is not a causal effect.",
            "The simulated PSI is not production monitoring.",
            "Nothing was deployed to Vertex AI.",
        ],
    }
    destination = Path(output_dir) if output_dir else PROJECT_DIR / "reports" / "decision"
    destination.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(destination / "model_comparison.csv", index=False)
    ablation.to_csv(destination / "ablation.csv", index=False)
    associations.to_csv(destination / "association_train.csv", index=False)
    validation_campaign.to_csv(destination / "campaign_validation.csv", index=False)
    test_campaign.to_csv(destination / "campaign_test.csv", index=False)
    if imbalance is not None:
        imbalance.to_csv(destination / "imbalance.csv", index=False)
    _write_scores(destination / "scores_validation.parquet", validation, y_validation, validation_probability, selected_validation)
    _write_scores(destination / "scores_test.parquet", test, y_test, test_probability, selected_test)
    (destination / "summary.json").write_text(json.dumps(_json_ready(summary), indent=2))
    if output_dir is None:
        model_path = PROJECT_DIR / "models" / "retention_pipeline.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"calibrator": calibrator, "ranker": pipeline, "policy": policy, "feature_set": feature_set},
            model_path,
        )
    if explanations.get("importance") is not None:
        explanations["importance"].head(20).to_csv(destination / "shap_importance.csv", header=["mean_abs_shap"])
        (destination / "shap_local.json").write_text(json.dumps(explanations["local"], indent=2))
    print(json.dumps({key: summary[key] for key in ("selected_model", "feature_set", "calibration_method", "test_average_precision")}, indent=2))
    return summary


def _safe_explain(pipeline, validation, probabilities):
    try:
        from src.explain import explain_sample

        importance, local, _, _, _ = explain_sample(
            pipeline, validation, pd.Series(probabilities, index=validation.index)
        )
        return {"importance": importance, "local": local}
    except Exception as exc:
        return {"importance": None, "local": [], "error": str(exc)}


def _write_scores(path, frame, labels, probabilities, selected):
    table = pd.DataFrame(
        {
            "customer_id": frame["customer_id"].to_numpy(),
            "churn": labels,
            "probability": probabilities,
            "monthly_charges": frame["monthly_charges"].to_numpy(),
            "selected": selected.astype(int),
        }
    )
    if "subscription_tier" in frame.columns:
        table["subscription_tier"] = frame["subscription_tier"].to_numpy()
    table.to_parquet(path, index=False)


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fit the retention study from the raw snapshot.")
    parser.add_argument("--smoke", action="store_true", help="Fit a tiny slice so the entry point can be tested.")
    args = parser.parse_args()
    if args.smoke:
        raw, _ = load_raw()
        positives = raw.loc[raw[TARGET] == 1].sample(n=40, random_state=RANDOM_STATE)
        negatives = raw.loc[raw[TARGET] == 0].sample(n=360, random_state=RANDOM_STATE)
        raw = pd.concat([positives, negatives], ignore_index=True)
        path = PROJECT_DIR / "reports" / "smoke_raw.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path, index=False)
        from src import config

        import src.study as self_module

        original = self_module.RAW_DATA
        self_module.RAW_DATA = path
        try:
            run_study(smoke=True, output_dir=PROJECT_DIR / "reports" / "smoke")
        finally:
            self_module.RAW_DATA = original
        return
    run_study(smoke=False)


if __name__ == "__main__":
    main()
