**Customer Churn Prediction**

![100,000 customers](https://img.shields.io/badge/customers-100%2C000-6D28D9)
![3.2% leave](https://img.shields.io/badge/customers_who_leave-3.2%25-6D28D9)
![Email discount](https://img.shields.io/badge/top_5%25_discount-5.8%25-4C1D95)

A subscription company cannot treat every customer as a leaver, and it cannot afford to notice a cancellation only after the revenue is gone. **3,200 of 100,000 customers leave (3.2%).** A model that calls nobody is right on 96.8% of rows and saves no one. The project ranks who is likely to leave, then prices a discount email for the people that rank puts on the list.

The data is a [public subscription snapshot](https://www.kaggle.com/datasets/aadinathr/subscription-churn-prediction-dataset): one row per customer, no offer flag, and no date when a customer left. `total_revenue` is exactly `tenure_months × monthly_charges` on every row. Annual value in this README is twelve times the current monthly price. It is a year of the bill, not a contract the customer signed. About 65% of each plan is month-to-month.

## What the exploration found

Basic and Standard hold the most leavers: **1,226** and **1,131**. That is volume. Basic is 39,931 customers (40% of the base) and has the lowest leave rate of the four plans.

| Plan | Customers | Leavers | Leave rate | Monthly price | One year | Annual value lost by leavers |
|---|---:|---:|---:|---:|---:|---:|
| Basic | 39,931 | 1,226 | 3.07% | 9.99 | 119.88 | 139,953 |
| Standard | 35,085 | 1,131 | 3.22% | 19.99 | 239.88 | 257,504 |
| Premium | 19,936 | 654 | 3.28% | 34.99 | 419.88 | 260,574 |
| Enterprise | 5,048 | 189 | 3.74% | 99.99 | 1,199.88 | 214,297 |

One Enterprise leaver removes the same annual value as ten Basic leavers. Across everyone who already left, Premium is the largest hole (260,574, 30% of lost annual value) and Basic is the smallest (16%), even though Basic has the most exits. The whole book, priced as a year of each current bill, is about **26.3 million**.

A chi-square test compares each category's leaver count with the count that category would have from its share of customers. Four categories clear 0.05:

| Category | Chi-square | p-value | What the rates show |
|---|---:|---:|---|
| `activity_trend` | 153.7 | < 0.001 | Declining leaves at 4.3%. Stable and Increasing leave at 2.7%. |
| `contract_type` | 75.1 | < 0.001 | Quarterly 3.8%, Monthly 3.4%, Annual 2.4%. Monthly still has 2,230 of the 3,200 exits because 65,101 customers are on that contract. |
| `survey_feedback_sentiment` | 49.1 | < 0.001 | The sentiment mix of leavers does not match each level's share of the base. |
| `payment_method` | 11.2 | 0.024 | A smaller gap than the three above. |

`subscription_tier` does not clear the line (chi-square 7.2, p = 0.065). Device, country, and gender do not either. Plan is dropped before modeling, together with gender, country, device, signup date, and total revenue. Total revenue repeats tenure times price, so keeping it would hand the model the same fact twice.

`nps_score` is the only column with missing values. The median fill sits inside the training pipeline. No row is dropped.

## How the model was built

The question for the model is the order of the list. Average precision scores that order with no cutoff. A shuffled list scores the 3.2% leave rate, so **0.032** is the floor. Accuracy, precision, recall, and F1 are reported at a cutoff. They do not choose the model.

**Split.** 30% is locked first (`test_size=0.3`, `random_state=42`, stratified on `churn`): **30,000** test customers, **960** leavers. The other **70,000** are the training rows. Five stratified folds on those 70,000 score every candidate. The test rows are scored after the choice.

**Preprocessing, fit on training rows only, inside the pipeline.**

- Nominal and binary columns (`payment_method`, `survey_feedback_sentiment`, `has_downloaded_content`, `auto_renew`, `survey_completed`, `promotional_opt_in`) go through one-hot encoding with the first level dropped.
- `contract_type` is ordered Monthly, Quarterly, Annual. `activity_trend` is ordered Declining, Stable, Increasing.
- Numeric columns are grouped from training skew and kurtosis. A long tail goes to a power transform. A flat, short-tailed column goes to min-max scaling, with a median imputer in front of it. The remaining numeric columns go to a standard scaler.

**Candidates, five-fold average precision.** Class weight on the logistic model and the tree is `balanced`. LightGBM uses a sample weight of stayers over leavers, about 30 to 1. The precision and recall in this table are the 0.5 reading. Average precision does not use that cut.

| Model | Average precision | Precision | Recall |
|---|---:|---:|---:|
| **Logistic regression, class weight** | **0.115** | 6.7% | 68.3% |
| LightGBM | 0.107 | 33.6% | 0.9% |
| XGBoost | 0.069 | 8.5% | 21.3% |
| K-nearest neighbors | 0.036 | 22.9% | 0.1% |
| Decision tree, class weight | 0.033 | 5.5% | 5.6% |
| Stratified dummy | 0.032 | 3.2% | 3.0% |

The logistic rank is about 3.6 times the dummy. Oversampling, undersampling, SMOTE, and SMOTE-Tomek were paired with logistic regression and did not beat class weight (best sampler average precision 0.114).

**The only tuned setting is `C`.** The grid is 0.01, 0.1, 1, and 10. Average precision refits the winner. **`C = 1`.** On the folds, read at a score of 0.3, that model has precision **4.5%** and recall **90.8%**. Average precision stays **0.115**. Moving the cutoff changes who is flagged. It does not change the order.

**What the coefficients say.** The largest weights that push the score down, toward staying, are product use (−1.99), tenure (−1.84), and email open rate (−1.58). The largest weights that push the score up are a completed survey (+1.11), a survey with no written response (+1.09), days since the last login (+0.37), and cancellation-page visits (+0.34). These are weights on scaled columns, not "one more month multiplies the odds by 1.84."

**The test reading at 0.3.** The score flags **19,120** of 30,000 customers and catches **871 of 960** leavers (recall 90.7%, precision 4.6%). The 89 missed leavers look like long-tenure, high-use customers, which is the pattern the negative coefficients learned. A confusion matrix on the training rows at the default 0.5 cut marks about **0.69** of actual leavers. That 0.69 is a share of people who already left and were pointed at. It is not the share of leavers a discount would keep.

Class-weight scores are a rank. They are not probabilities. A constant 3.2% forecast has a Brier score near 0.031. These scores must not be dropped into a discount formula as if they were chances.

## What the rank implies for a discount email

The email list is the top **5%** of the test scores: **1,500** of 30,000 customers. Ties in the score put the more expensive plan first. The last person on this list still scores **0.77**.

A send is priced at **0.01**. That is above raw delivery (a bulk sender is a fraction of a cent per message) and still in the range of a loaded email. The **1,200** budget is a monthly tool for a list of about 100,000 people: published monthly prices checked in late 2026 were about 800 for Mailchimp Standard and about 1,380 for Klaviyo Email at that list size. Those prices move. At one cent, 1,200 would buy 120,000 sends, so the budget does not shorten this wave. The money spent on these 1,500 emails is **15**.

Of those 1,500, **201** left. The observed leave rate on the list is **13.4%**. The discount uses that rate, not the raw score:

`discount = leave rate × save rate / (1 − leave rate × (1 − save rate))`

The save rate is an assumption: **40%** of the people who would have left stay because of the discount. Nothing in the file measures that. With a 13.4% leave rate the formula gives **5.83%** off the next year of the bill (about 5.8%).

| Plan | Emails | True leavers | Discount for one year | Revenue if they leave as observed | Revenue if every email stays at the discount | Send cost | Times the send cost comes back | Profit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enterprise | 79 | 17 | 69.94 | 71,033 | 85,310 | 0.79 | 18,073 | 14,277 |
| Premium | 324 | 34 | 24.47 | 116,431 | 122,258 | 3.24 | 1,798 | 5,824 |
| Standard | 580 | 77 | 13.98 | 114,108 | 124,060 | 5.80 | 1,716 | 9,946 |
| Basic | 517 | 73 | 6.99 | 50,671 | 55,676 | 5.17 | 969 | 5,000 |
| **Total** | **1,500** | **201** |  | **352,242** | **387,304** | **15** | **2,337** | **35,047** |

Revenue if they leave as observed is the full price of the people on the list who stayed, and zero from the 201 who left. Revenue if every email stays is the discounted price of all 1,500. The gap is about **35,062**. Profit subtracts the 15 of send cost. That postage comes back thousands of times because a cent is not the real offer. The discount already given up inside the two revenue columns is the cost that matters.

That second revenue column assumes every recipient stays. The 40% save rate is used only to set the 5.83% discount. If only 40% of the 201 leavers stayed, profit on this list is about **1,691**. The same rule on the next 1,500 names, the slice from 5% to 10%, is still negative, which is why the wave stops at 5%. The 0.69 on the training matrix does not justify the 40%.

## A second planning file

`notebooks/src/offer_policy.py` answers a different question with a different model. It keeps the same 30% test locked, splits the 70% into 52,500 train and 17,500 validation, and compares a histogram gradient boosting tree with two logistic models. The tree wins average precision (0.118 on the folds) and is then sigmoid-calibrated. Under a hypothetical 20 cost, a 500 margin, and a 40% save rate, validation profit is positive for about the top 4% of scores (709 people, about 8,500 of expected profit) and negative from the top 15% onward. Those dollars are not the email campaign above, and the class-weight logistic pages are not that tree.

## Where to read the work

| File | What it shows |
|---|---|
| `notebooks/01-na-eda.ipynb` | Data checks, plan volume versus leave rate, and the category tests |
| `notebooks/01-na-model.ipynb` | The model comparison, the `C = 1` logistic, and the discount email table |
| `notebooks/01-na-final-insights.ipynb` | Who the logistic list catches and who it misses |
| `notebooks/src/offer_policy.py` | The separate calibrated-tree policy |
| `app/streamlit_app.py` | The executive brief: the book, the rank, who is missed, the discount email, then the separate tree-policy tool |
| `reports/decision/` | Scores and tables for the tree policy |

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=notebooks python -m src.offer_policy
python -m unittest tests/test_offer_policy.py
streamlit run app/streamlit_app.py
```

The email table is the last code cell of `notebooks/01-na-model.ipynb`. It needs the grid search in that notebook to have been run. `LIST_SHARE` is 0.05, `EMAIL_COST` is 0.01, `BUDGET` is 1,200, and `SAVE_RATE` is 0.40. The 1,200 is a monthly email tool. This wave spends 15.

## Limits

The 40% save rate is an input. The snapshot has no offer, so it cannot confirm the rate or the 35,047. The "everyone stays" column is a ceiling on this list, not a forecast. Under the 40% rule this list is about **1,691**. Class-weight scores rank the list. The 13.4% leave rate used in the discount is the historical share of true leavers on that list. The one-cent send cost and the 1,200 tool budget are planning prices, not an invoice. Plan was not a significant category, and the campaign still splits dollars by plan because the price differs. The right next measurement is a randomized discount, on these 1,500 people, with a future window the file does not have.
