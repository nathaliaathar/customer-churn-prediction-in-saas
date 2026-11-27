![Customer Churn Prediction in SaaS](../app/assets/banner.jpg)

# Which Customers Will Cancel Next? Predicting Churn in a SaaS Business

## A data science project that turns 100,000 customers into a weekly call list, and explains every name on it

**TL;DR for busy readers**

- I built a model that ranks 100,000 subscription customers by how likely they are to cancel.
- Contacting the riskiest 1 in 5 customers reaches **52%** of everyone who would leave. Picking people at random reaches 20%.
- The three strongest warning signs: no login for a month, being in the first 6 months, and visiting the cancellation page.
- I chose a simple, explainable model over a complex one because it ranked customers just as well **and** a manager can read why each customer is on the list.
- The result is a dashboard a customer success team could open on Monday morning. [Try the live app](https://customer-churn-prediction-in-saas.streamlit.app/).

---

## The business problem

Every time a subscriber cancels, the company loses recurring revenue. Winning a new customer costs more than keeping an existing one, but a customer success team cannot call everyone.

So the real question is not "who will cancel?" but **"who should we call first this week, and what should we say?"**

The data is a [public subscription dataset](https://www.kaggle.com/datasets/aadinathr/subscription-churn-prediction-dataset): 100,000 customers, one row each, describing how they use the product, how they pay, and how they rate the service. About **3 in 100 cancel**.

## Why accuracy is the wrong score

With only 3% of customers leaving, a model that predicts "nobody leaves" is 97% accurate and completely useless. It finds none of the customers we care about.

Instead, I measured how well each model puts the real churners **at the top of the list** (a metric called average precision). A random list scores about 0.03. My chosen model scores about 0.11, roughly **3 times better than chance**. To make sure that number was not flattered by the model selection itself, I set aside 20% of the customers before choosing anything. On those unseen customers, the model still scores 0.10.

## The choice: a model a manager can trust

I compared several models: logistic regression, a decision tree, XGBoost, LightGBM, and others.

| Model | Finds churners | Can a manager read it? |
|---|---|---|
| Random guess | Baseline (0.03) | No |
| **Logistic regression** | **Best (0.11)** | **Yes** |
| LightGBM | Close (0.10) | No |
| Decision tree, XGBoost, others | Lower | Mostly no |

The complex models did not produce a better list. Logistic regression won the comparison **and** stays explainable: every customer habit has a clear weight that pushes the risk up or down. That is what lets the team act on it.

Because so few customers cancel, I trained the model on a balanced sample (the same number of leavers and stayers) so it would not ignore cancellations, then corrected its probabilities back to the real 3.2% rate.

## What the data says to do

![Where churn comes from, and how the action plan targets it](images/where-churn-comes-from.png)
*The violet bar is the group most likely to leave. The dashed line is the 3.2% average.*

**1. Quiet customers are leaving customers.**
Customers who have not logged in for a month leave **3.6 times** more often than those who logged in this week. *Action: re-engage after a few days without a login.*

**2. The first months decide everything.**
Customers in their first 6 months leave **3.3 times** more often than customers of more than 3 years. *Action: invest in onboarding early.*

**3. The cancellation page is a last chance.**
Three or more visits mean a **13.4%** chance of leaving, versus **2.6%** for customers who never opened it. *Action: offer a pause, a cheaper plan, or a call on that page.*

**4. Working the list from the top pays off.**
Contacting the riskiest **20%** of customers reaches **52%** of all churners.

What does **not** matter: age, gender, and device carry almost no weight. They are not good campaign ideas.

## From model to tool: the dashboard

A model in a notebook does not save customers. So I built a Streamlit dashboard in the spirit of tools like Gainsight and ChurnZero. You can [open the live app](https://customer-churn-prediction-in-saas.streamlit.app/) and try it yourself, no install needed.

**Accounts at risk.** The team sets how many accounts it can contact this week. The app flags that many as high risk, shows the revenue on the line, and suggests one action per account.

![Accounts at risk dashboard](images/dashboard_accounts_at_risk.png)
*Accounts at risk: the weekly call list, with revenue at stake and one suggested action per account.*

**Customer 360.** One customer at a time: their chance of leaving, the habits raising or lowering it, a recommended playbook, and a what-if test. Turning on auto-renew or bringing a quiet customer back updates the probability instantly.

![Customer 360 dashboard](images/dashboard_customer_360.png)
*Customer 360: why this customer scored high risk, and the playbook to keep them.*

## What I learned

- **Pick the metric that matches the decision.** Accuracy hid the problem; ranking quality revealed it.
- **Simple can win.** The explainable model was as good as the complex ones, and far more useful.
- **Deliver a tool, not just a score.** The value is in a list a team can act on this week.

## Try the app and see the code

The dashboard is live: [customer-churn-prediction-in-saas.streamlit.app](https://customer-churn-prediction-in-saas.streamlit.app/)

The full project, with notebooks, the saved model, and the dashboard, is on GitHub: [customer-churn-prediction-in-saas](https://github.com/nathaliaathar/customer-churn-prediction-in-saas)

*Thanks for reading! I'm Nathalia Aben Athar, and I build data science projects that turn data into decisions. Let's connect on LinkedIn.*
