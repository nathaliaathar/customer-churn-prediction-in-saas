import pandas as pd

from sklearn.model_selection import cross_validate, GridSearchCV

from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler


RANDOM_STATE = 42

#1
def build_classification_pipeline(classifier, preprocessor=None):
    if preprocessor is not None:
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
                ("classifier", classifier),
            ]
        )
    else:
        pipeline = Pipeline(
            [
                ("sampler", RandomUnderSampler(random_state=RANDOM_STATE)),
                ("classifier", classifier),
            ]
        )

    model = pipeline

    return model

#2
def train_and_validate_classification_model(
    X,
    y,
    cv,
    classifier,
    preprocessor=None,
):

    model = build_classification_pipeline(
        classifier,
        preprocessor,
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=[
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "average_precision",
        ],
    )

    return scores

#3
def grid_search_cv_classifier(
    classifier,
    param_grid,
    cv,
    preprocessor=None,
    return_train_score=False,
    refit_metric="roc_auc",
):
    model = build_classification_pipeline(classifier, preprocessor)

    grid_search = GridSearchCV(
        model,
        cv=cv,
        param_grid=param_grid,
        scoring=[
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "average_precision",
        ],
        refit=refit_metric,
        n_jobs=-1,
        return_train_score=return_train_score,
        verbose=1,
    )

    return grid_search

#4
def organize_results(results):

    for key, value in results.items():
        results[key]["time_seconds"] = (
            results[key]["fit_time"] + results[key]["score_time"]
        )

    results_df = (
        pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    )

    results_expanded = results_df.explode(
        results_df.columns[1:].to_list()
    ).reset_index(drop=True)

    try:
        results_expanded = results_expanded.apply(pd.to_numeric)
    except ValueError:
        pass

    return results_expanded
