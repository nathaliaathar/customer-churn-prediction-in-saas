![Customer Churn Prediction in SaaS](app/assets/banner.jpg)

![100,000 customers](https://img.shields.io/badge/customers-100%2C000-6D28D9)
![3.2% leave](https://img.shields.io/badge/customers_who_leave-3.2%25-6D28D9)
![Logistic regression](https://img.shields.io/badge/chosen_model-logistic_regression-4C1D95)
[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-prediction-in-saas.streamlit.app/)

A subscription company loses a customer every time someone cancels. Winning a new customer costs more than keeping one, but a success team cannot call everyone. This project ranks the customers most likely to leave, explains why, and turns that list into a weekly plan.

The data is a [public subscription dataset](https://www.kaggle.com/datasets/aadinathr/subscription-churn-prediction-dataset): 100,000 customers, one row each, with how they use the product, how they pay, and how they feel about the service. About **3 in 100 cancel**.

![Confusion matrix of the final model](reports/images/confusion_matrix.png)

Scored on a test set of 20,000 customers it never saw, the final model catches **65%** of the customers who leave (415 of 640). The price is false alarms: 32% of the customers who stay are flagged too, which is why the team works the list from the riskiest customer down instead of calling everyone flagged.

## The decision a recruiter should look for

Accuracy is the wrong score here. A model that never flags anyone is 97% accurate and still useless, because it finds none of the customers who leave.

So the project tries several models and keeps the one that does two jobs at once:

1. It puts the customers who really leave near the top of the list.
2. A manager can read why a customer is on that list, and what to do about it.

| Model | What it is | Finds the customers who leave | Can a manager read it? |
|---|---|---|---|
| Random guess | Flags people at the real 3.2% rate | The floor. Score about 0.03 | No |
| **Logistic regression** | One weight per customer habit | **Best. Score about 0.11, roughly 3 times a random guess** | **Yes. Each habit pushes the risk up or down** |
| LightGBM | A more complex tree model | Close, about 0.10 | No. It does not say which habit mattered |
| Decision tree, XGBoost, and other standard classifiers | Tried in the same comparison | None beat logistic regression on the ranking | No |

The score in that table is average precision: it only cares about the rare customers who leave, and about whether they rank above everyone else. A random list scores about 0.03. Logistic regression scores about 0.11. LightGBM was close, and both catch about 2 in 3 churners, so the extra complexity did not buy a better list. Logistic regression won the comparison and stayed explainable, which is why the action plan and the dashboard are built on it.

Those scores come from the cross-validation used to pick the model, so they are slightly optimistic. To check, 20% of the customers were set aside before any choice was made, and the whole selection was repeated on the other 80%. On that untouched 20%, the model scores **0.103** (random: 0.032), and the riskiest 1 in 5 customers hold **50%** of those who leave.

Because only 3 in 100 customers leave, the chosen model is trained on a balanced sample, with the same number of people who leave and people who stay. That stops it from ignoring the cancellations. The probability shown in the app is then corrected back to the real 3.2% rate. The raw model number is still available, under "Model details".

The corrected probabilities hold up. Scored on customers the model did not train on, a group shown about 2% churns at about 2%, and the riskiest group, shown 10.3%, churns at 11.2%.

![Calibration curve](reports/images/calibration_curve.png)

## What the data says to do

The violet bar in each chart is the group most likely to leave. The dashed line is the 3.2% average.

![Where churn comes from](reports/images/where-churn-comes-from.png)

- Customers who have not logged in for a month leave **3.6 times** more often than customers who logged in this week. Reach them before they go quiet.
- Customers in their first 6 months leave **3.3 times** more often than customers who have stayed more than 3 years. The first months are where onboarding pays off.
- Three or more visits to the cancellation page mean a **13.4%** chance of leaving, against **2.6%** for customers who never opened it. That page should offer a pause, a cheaper plan, or a call.
- Working the list from the top is the point of the model. Contacting the riskiest **1 in 5** customers reaches **52%** of everyone who leaves. Contacting people at random would reach 20%.

The same model gives almost no weight to age, gender, or device. Those are not campaign ideas.

## A tool the team can open

The notebooks choose the model. The dashboard is what a customer success manager would use on Monday morning, in the spirit of tools like Gainsight and ChurnZero.

- **Accounts at risk.** The team sets how many accounts it can contact this week. The app marks that many as high risk, shows the monthly revenue on the list, and suggests one action per account.
- **Customer 360.** One customer: the chance they leave, the habits that raise or lower that chance, a playbook, and a what-if test. Turning on auto-renew, or bringing a quiet customer back, updates the probability on the spot. That shows how the score reacts, not the proven effect of the action, so an action should be tested on a small group first.

**[Open the live app](https://customer-churn-prediction-in-saas.streamlit.app/)**, no install needed. To run it locally:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

![Accounts at risk](reports/images/dashboard_accounts_at_risk.png)

![Customer 360](reports/images/dashboard_customer_360.png)

## Where to read the work

| File | What it shows |
|---|---|
| `notebooks/Statistics-EDA.ipynb` | Who the customers are, and which habits differ between people who leave and people who stay |
| `notebooks/Model-normal.ipynb` | The same models trained on the data as it is, with 3% cancellations |
| `notebooks/Model-rus.ipynb` | The comparison above, the reason logistic regression was kept, and the action plan |
| `models/logistic_regression_rus.joblib` | The saved model behind the dashboard |
| `references/01_data_dictionary.md` | Every column, in plain language |

The notebooks also compare LightGBM and XGBoost, so install `pip install -r requirements-notebooks.txt` before running them. Open the notebooks from the `notebooks/` folder. Paths live in `notebooks/src/config.py`.
