# Customer churn prediction in SaaS

A subscription snapshot has 100,000 customers and a 3.2% leave rate. A model that contacts nobody is right on 96.8% of rows and saves no one. This project ranks who is more likely to leave, then decides who should receive a retention offer under explicit money assumptions.

The selected model is an unweighted logistic regression. A short random search did not clear the fold noise, so the penalty stays at `C = 1`. Sigmoid calibration is applied because it had the better validation Brier score. On the held-out 30,000 customers, average precision is **0.105** (bootstrap 95% interval **0.090 to 0.124**). A shuffled list scores **0.032**.

The offer rule is frozen on the validation scores before the test labels are read. Under a hypothetical $20 offer cost, a 40% save rate, and a 70% contribution share of the annual bill, the rule contacts customers with positive expected value, expensive plans first. That is **172** validation customers and about **$2,245** of expected profit. The same frozen rule contacts **267** test customers. Those dollars are not cash. The save rate was not measured.

## Why accuracy is the wrong score

Average precision is the selection metric. It reads the ranking and does not need a cutoff. Precision, recall, and F1 describe a list length. They do not choose the model. Class-weighted scores from an earlier notebook are a rank, not a chance of leaving. This study uses an unweighted logistic model, whose validation Brier score is already about **0.030**, in line with a constant 3.2% forecast. Sigmoid calibration changes that Brier score only in the fourth decimal. Isotonic calibration does not improve it.

## Data and the split

The training entry point reads `data/subscription_churn_dataset.csv`. It does not start from the treated parquet. There is no churn date and no future window, so the split is random and stratified: 30% test, then a validation slice of the remainder (`random_state=42`). This is not temporal validation. The same split was already inspected in earlier iterations, so the test numbers are a final check on a familiar partition, not an external cohort.

`total_revenue` equals `tenure_months × monthly_charges` (max gap about 1e-12) and is dropped as a duplicate. `signup_date` is dropped because there is no prediction date to turn it into a lag. `customer_id` is an identifier. No customer id is duplicated.

Columns are not dropped because a chi-square test is insignificant. On the training customers, a contingency chi-square with Cramér's V and a Bonferroni adjustment finds small associations for activity trend (V = 0.041), auto-renew, contract, and survey sentiment. Plan, country, device, and gender do not clear the adjusted line. Cramér's V values are all small. Association is not predictive usefulness, and neither is a cause.

`cancellation_page_visits` has no timestamp. An ablation with the leading tree dropped average precision from 0.115 to 0.098, which is more than one fold standard deviation, so the column stays in. The file still does not say whether the visit happened before the decision to cancel. Two engineered columns, a missing-NPS flag and a support-friction sum, did not clear that bar and stay out.

## Architecture

```text
raw CSV
  -> deterministic cleaning (no use of the label)
  -> stratified train / validation / test
  -> preprocessor fit inside each fold
  -> model comparison on training folds
  -> ablation and a short random search
  -> sigmoid calibration fit on the training customers
  -> offer rule chosen on validation scores and prices
  -> one test evaluation
  -> joblib pipeline + reports/decision/
```

Reusable logic lives in `notebooks/src/`. Notebooks keep the earlier exploration. `notebooks/01-na-model.ipynb` is a historical benchmark: its discount table used test outcomes to set the discount, and that rule is retired. `app/streamlit_app.py` reads the saved artifacts and does not refit.

## Model comparison

Three stratified folds on the training customers. The same folds score every candidate. Times are the cross-validation wall time on this machine.

| Model | CV average precision | Fold standard deviation |
|---|---:|---:|
| XGBoost | 0.115 | 0.012 |
| Histogram gradient boosting | 0.114 | 0.015 |
| **Logistic regression** | **0.110** | **0.006** |
| Logistic regression, class weight | 0.106 | 0.006 |
| Random forest | 0.104 | 0.005 |
| LightGBM | 0.103 | 0.007 |
| Dummy, constant base rate | 0.032 | 0.000 |

XGBoost has the highest point estimate. The lead over logistic regression (0.005) is smaller than XGBoost's fold standard deviation (0.012), so the simpler model is selected. A search over `C` in {0.1, 1, 10} reached 0.110 and did not clear that bar. Resampling inside the logistic folds did not beat class weight, and class weight did not beat the unweighted model on average precision.

A nested check on the shortlist of logistic regression, class-weight logistic regression, and histogram gradient boosting chose logistic regression in two of the three outer folds and the tree in one. Outer average precision was 0.107, 0.099, and 0.116. That is a stability check of the shortlist, not a claim that every model was nested.

## Held-out ranking

Calibrated logistic scores on the 30,000 test customers:

| List | Precision | Recall | Lift |
|---|---:|---:|---:|
| Top 1% | 20.3% | 6.4% | 6.4× |
| Top 5% | 13.1% | 20.5% | 4.1× |
| Top 10% | 10.7% | 33.5% | 3.4× |
| Top 20% | 8.1% | 50.3% | 2.5× |

Test ROC-AUC is 0.738. Test Brier score is 0.030. Test log loss is 0.129. These list metrics did not choose the model or the offer.

## What the ranker uses

SHAP on the uncalibrated logistic ranker, mean absolute value on a validation sample, puts tenure, cancellation-page visits, days since login, product use, and email open rate at the top. These are associations inside the model. Changing a column in the file is not evidence that changing that behavior would change churn.

## The offer

For each customer the expected incremental profit is:

`probability × 0.40 × (0.70 × 12 × monthly bill) − 20`

The 0.40, the 0.70, and the $20 are assumptions. Ranking by this value beats ranking by probability alone on the validation customers ($2,245 versus $587 of expected profit). The frozen rule keeps positive-value customers, then applies the budget and the capacity cap. A flat $500 margin is a separate scenario (821 validation customers, about $7,937 of expected profit). Those two profit numbers use different margins and are not two measurements of the same campaign.

On the test scores the frozen value rule expects about **$3,196** and contacts **267** people, of whom **30** had already left. The 30 is an evaluation count. It was not used to set the list.

## An experiment that has not been run

Inside the validation target list, historical churn is 18.6%. Detecting a two-point absolute drop, at 5% significance and 80% power, needs about **5,689** customers per arm. The list has **172** people, so one wave is not enough: on the order of **34** eligible waves, or a wider eligible population. Randomize 50/50 inside the band, stratified by score and plan, and analyze by intention to treat. The dataset has no randomized offer, so no uplift model is trained. A high score means a higher modeled chance of leaving if nothing is done. It does not mean the offer will change that customer's mind.

## Reproduce

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ci.txt
PYTHONPATH=notebooks python -m unittest discover -s tests
PYTHONPATH=notebooks python -m src.study
streamlit run app/streamlit_app.py
PYTHONPATH=notebooks python scripts/infer.py path/to/customers.csv
```

`python -m src.study` refits from the raw CSV and rewrites `reports/decision/` and `models/retention_pipeline.joblib`. The Streamlit app only reads those files. A smoke fit of the same entry point is `python -m src.study --smoke`.

Docker: `docker build -f deploy/Dockerfile -t retention-policy .` then `docker run -p 8501:8501 retention-policy`. That image does not call Google Cloud. `deploy/vertex.md` is a sketch. Nothing has been deployed to Vertex AI.

## Limits

The save rate, the contribution share, and the offer cost are inputs. Expected profit is not a forecast of cash. The random split is not a point-in-time validation. The test partition was used in earlier rounds. Cancellation-page visits remain in the model because dropping them hurts the rank, and their timing is still unknown. The simulated PSI in the summary is a shifted copy of training data, not production drift. No alert threshold is claimed for that PSI.
