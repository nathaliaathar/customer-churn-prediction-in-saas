"""Explanations of the fitted ranker.

SHAP values describe the model. They are not the effect of changing a
customer's behavior in the world.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def explain_sample(pipeline, frame, probabilities, max_rows=400, random_state=42):
    """Global and local SHAP values on a sample of already scored customers."""
    import shap

    sample = frame.sample(n=min(max_rows, len(frame)), random_state=random_state)
    transformed = pipeline.named_steps["preprocessor"].transform(sample)
    names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    classifier = pipeline.named_steps["classifier"]
    tree_names = ("HistGradientBoosting", "RandomForest", "LGBM", "XGB", "GradientBoosting")
    if any(token in type(classifier).__name__ for token in tree_names):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(transformed)
    else:
        explainer = shap.LinearExplainer(classifier, transformed)
        shap_values = explainer.shap_values(transformed)
    shap_values = np.asarray(shap_values)
    if isinstance(shap_values, list):
        shap_values = np.asarray(shap_values[1])
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=names).sort_values(ascending=False)
    local = []
    ranked = probabilities.loc[sample.index].sort_values(ascending=False)
    picks = list(ranked.head(3).index) + list(ranked.tail(3).index)
    position = {index: row for row, index in enumerate(sample.index)}
    for index in picks:
        row = position[index]
        contributions = pd.Series(shap_values[row], index=names).sort_values(key=np.abs, ascending=False).head(5)
        local.append(
            {
                "customer_id": frame.loc[index, "customer_id"] if "customer_id" in frame.columns else str(index),
                "probability": float(probabilities.loc[index]),
                "top_contributions": [
                    {"feature": feature, "shap": float(value)} for feature, value in contributions.items()
                ],
            }
        )
    return importance, local, shap_values, names, sample
