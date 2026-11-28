![Customer Churn Prediction in SaaS](../app/assets/banner.jpg)

# The Monday Morning List: Which Customers Will Cancel

## A customer success team cannot call 100,000 people. This project decides who to call first, and what to say.

**If you only have a minute**

- About **3 in 100** subscribers cancel. A model that says "nobody leaves" is 97% accurate and finds none of them.
- On 20,000 customers the model had never seen, it catches **65%** of the people who leave. Contacting the riskiest **1 in 5** reaches about **half** of them. Calling at random would reach 20%.
- The warning signs are simple: a month without a login, the first six months on the plan, and visits to the cancellation page.
- A simple model beat the complex ones, and a manager can read why each customer is on the list.
- The list is a [live dashboard](https://customer-churn-prediction-in-saas.streamlit.app/). No install.

---

## A team, a Monday, and too many names

Picture the customer success team on Monday morning. They can make a few hundred calls. The company has 100,000 subscribers. Winning a new customer costs more than keeping one, but nobody can call everyone.

So the useful question is not "who will cancel?" It is **"who should we call first this week, and what should we say when they pick up?"**

The data is a [public subscription dataset](https://www.kaggle.com/datasets/aadinathr/subscription-churn-prediction-dataset): one row per customer, covering how they use the product, how they pay, and how they feel about the service. About 3 in 100 cancel.

## The model that scores 97% and saves nobody

With so few cancellations, accuracy is a trap. A model that predicts "this customer stays" for every single person is 97% accurate. It is also useless. It never names anyone the team should call.

I threw that score out and asked a different question: **when the model ranks everyone from riskiest to safest, do the people who really leave end up near the top?** That score is called average precision. A shuffled list scores about 0.03, the real cancellation rate. A useful list scores higher.

I tried the usual candidates: logistic regression, a decision tree, XGBoost, LightGBM, and a few more. Logistic regression scored about **0.11**, roughly three times a random list. LightGBM was close, at about 0.10. Nothing else came near.

| Model | What it is | Finds the customers who leave | Can a manager read it? |
|---|---|---|---|
| Random guess | Flags people at the real 3.2% rate | The floor. About 0.03 | No |
| **Logistic regression** | One weight per customer habit | **Best. About 0.11** | **Yes. Each habit pushes the risk up or down** |
| LightGBM | A more complex tree model | Close, about 0.10 | No. It does not say which habit mattered |
| Decision tree, XGBoost, and the others | Tried in the same comparison | None beat logistic regression | No |

Those 0.11 and 0.10 come from the same cross-validation I used to pick a winner, so they are a little flattering. To check, I locked away 20% of the customers **before** choosing anything, repeated the whole selection on the other 80%, and scored the winner once on the 20,000 people it had never seen.

On that untouched test, the score is **0.103** against **0.032** for a random list. The model catches **65%** of the customers who leave, 415 of 640. The cost is false alarms: 32% of the people who stay are flagged too. That is exactly why the team should not call everyone the model flags. They should start at the top of the list and stop when the week runs out.

![Confusion matrix of the final model](images/confusion_matrix.png)
*Held-out test of 20,000 customers, set aside before the model was chosen. Each row adds up to 100%.*

## Why the simple model won

LightGBM was close enough that a more complex model was tempting. I kept logistic regression anyway, for a reason that has nothing to do with the third decimal place.

A manager can read it. Every habit has one weight. A long silence pushes the risk up. Turning on auto-renew pushes it down. Longer contracts (monthly, then quarterly, then annual) push it down too. When someone asks "why is this customer on my list?", the answer is a sentence, not a feature-importance chart.

Because only 3 in 100 customers leave, I trained the model on a balanced sample, with the same number of people who leave and people who stay. Otherwise it learns to ignore the cancellations. The probability shown in the app is then corrected back to the real 3.2% rate.

A corrected number is only useful if it means what it says. I checked. Among customers the model did not train on, a group shown about a 2% chance really does leave at about 2%. The riskiest group, shown 10.3%, leaves at 11.2%. The points sit on the diagonal.

![Calibration curve](images/calibration_curve.png)
*If the app says 10%, about 10% of those customers leave.*

## What I would tell the team on Monday

The violet bar in each chart is the group most likely to leave. The dashed line is the 3.2% average.

![Where churn comes from, and how the action plan targets it](images/where-churn-comes-from.png)

**Start with the quiet ones.** Customers who have not logged in for a month leave **3.6 times** more often than customers who logged in this week. A message after a few silent days is cheaper than a save offer after they have already decided.

**Protect the first six months.** New customers leave **3.3 times** more often than people who have stayed more than three years. Onboarding is where the money is.

**Treat the cancellation page as a last conversation.** Three or more visits mean a **13.4%** chance of leaving, against **2.6%** for someone who never opened it. That page should offer a pause, a cheaper plan, or a person.

**Work down from the top, then stop.** On the chart above, contacting the riskiest 1 in 5 customers reaches **52%** of everyone who leaves. On the 20,000 customers locked away before I chose the model, that share is **50%**. Calling the same number of people at random reaches 20%.

And a few things I would not spend a campaign on: age, gender, and device. The model gives them almost no weight. Longer contracts go with *less* churn, both in the model and in the raw data, so offering a monthly customer a longer plan is worth a small test, not a blanket change.

## The list, in a tool the team can open

A ranking in a notebook does not save a customer. So I built the thing a success manager would open on Monday, in the spirit of tools like Gainsight and ChurnZero. [It is live. No install.](https://customer-churn-prediction-in-saas.streamlit.app/)

**Accounts at risk** is the weekly plan. The team sets how many accounts it can contact. The app marks that many as high risk, shows the monthly revenue sitting on the list, and suggests one action per account.

![Accounts at risk dashboard](images/dashboard_accounts_at_risk.png)
*The weekly call list, with the revenue at stake and one suggested action per account.*

**Customer 360** is the call itself. One customer: the chance they leave, the habits pushing that chance up or down, and a playbook. There is also a what-if. Turn on auto-renew, or bring a quiet customer back, and the probability updates on the spot. That shows how the score reacts. It does not prove the action would work, so anything the team takes from it should be tried on a small group first.

![Customer 360 dashboard](images/dashboard_customer_360.png)
*Why this customer is high risk, and the playbook for keeping them.*

## What I would want a hiring manager to notice

The interesting part was not the algorithm. It was refusing a flattering score. Accuracy made a useless model look excellent. The ranking score made the choice obvious, and a test set locked away before that choice kept the result honest.

Simple won. Logistic regression matched the complex models and could explain itself, which is what turns a score into a conversation.

And the project ends where the team starts: a list with a length, a reason, and a next step. [Open the app](https://customer-churn-prediction-in-saas.streamlit.app/), or read the notebooks, the saved model, and this write-up on [GitHub](https://github.com/nathaliaathar/customer-churn-prediction-in-saas).

*Thanks for reading. I'm Nathalia Aben Athar, a data analyst working on the decisions behind revenue, conversion, and retention. [Let's connect on LinkedIn.](https://www.linkedin.com/in/nathalia-aben-athar-897baa1a9)*
