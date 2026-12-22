# RevenueIQ — Revenue & Retention Intelligence

A SaaS subscription snapshot contains **100,000 anonymized customers** (`96,800` active, `3,200` churned — a **3.20%** observed exit rate). A naive classifier that predicts zero churn is **96.8% accurate** while protecting **$0** of recurring revenue, and a naive commercial rule that sends offers to the **500 highest-paying accounts** wastes budget on stable customers who would have renewed anyway.

**RevenueIQ** combines a frozen, sigmoid-calibrated churn model, exact linear SHAP explainability, a value-gated financial decision engine, and a deterministic **Intelligent Analytics Copilot** in a four-workspace Streamlit application. The app is fully self-contained: **no API keys, external LLM services, or paid subscriptions** are required, so it deploys for free on Streamlit Community Cloud.

---

## 1. Business Problem & Objectives

Subscription businesses face three linked retention challenges:

1. **Severe class imbalance (`3.20%` exit rate):** Accuracy hides churn risk; ranking quality must be judged with **Average Precision (PR-AUC)** and probability calibration (**Brier score**) rather than arbitrary classification cutoffs.
2. **Misalignment between churn risk and commercial value:** High churn probability in low-bill accounts (`Basic` `$6.99–$14.99/mo`) can fail to cover a `$20` intervention cost, while high-bill accounts (`Enterprise` `$99.99/mo`) average only `3.18%` churn without risk scoring.
3. **Executive trust in conversational analytics:** Free-form LLM chatbots can hallucinate arithmetic; every number shown to executives must come from validated, deterministic Python tools with explicit scenario assumptions, horizon disclosures, and audit trails.

**Objectives:**
- Quantify propensity-weighted annualized revenue exposure across `96,800` active accounts (`$25.38M` annualized recurring billing, `$798,839.55` expected revenue exposure).
- Prioritize retention budgets using **positive-expected-profit gating** (`expected_incremental_profit > $0`), supporting both uniform baseline assumptions and optional **segment-level unit economics**.
- Provide an executive **Intelligent Analytics Copilot** that answers multi-turn business questions in plain English via **11 Pydantic-validated Python tools**, with every figure computed deterministically and fully auditable.

---

## 2. System Architecture

```text
data/subscription_churn_dataset.csv (100,000 synthetic SaaS customers, 37 columns)
  │
  ├─► Offline Validated ML Study (notebooks/src/study.py — frozen, never refit by UI)
  │     ├── Deterministic cleaning (drops duplicate total_revenue & timestamp-free signup_date)
  │     ├── Stratified split: 52,500 train / 17,500 validation / 30,000 test (random_state=42)
  │     ├── 3-fold CV model selection + feature ablation + sigmoid (Platt) calibration
  │     └── Artifacts: models/retention_pipeline.joblib + reports/decision/*
  │
  └─► RevenueIQ Runtime Engine (notebooks/src/copilot/)
        ├── AnalyticsStore (store.py): scores 100k rows once + LinearSHAP attributions
        ├── Financial Engine (finance.py): unit economics, positive-EV gating,
        │     segment-level scenario overrides, sensitivity grids & non-ML baselines
        ├── Approved Tool Registry (tools.py): 11 Pydantic-validated read-only tools
        ├── Guardrails (guardrails.py): blocks prompt injection, SQL/code, PII & causal claims
        ├── Language Understanding (nlu.py): synonym normalization, intent classification,
        │     follow-up resolution, help & out-of-scope detection
        └── Intelligent Analytics Copilot (agent.py + planner.py):
              ├── Entity extraction: customer IDs, segments, budgets, costs, effectiveness, margins
              ├── Conversation context: last customer, filters, assumptions & intent
              └── Deterministic multi-tool planner & data-driven executive synthesis
                    │
                    ▼
        Streamlit Workspace (app/streamlit_app.py)
          ├── 1. Executive Overview (+ collapsible Model & Methodology panel)
          ├── 2. Customer Explorer (in-session Details navigation + customer SHAP)
          ├── 3. Retention Strategy Simulator (uniform + advanced segment-level mode)
          └── 4. Intelligent Analytics Copilot (recommendation, 3 KPI cards, visuals & audit)

  Optional, not used by the app: src/copilot/optional_llm.py (OpenAI-compatible LLM adapter)
```

---

## 3. Technology Stack

- **Machine Learning & Explainability:** `scikit-learn 1.9.1`, `shap 0.49.1`, `xgboost`, `lightgbm`, `imbalanced-learn`, `joblib`
- **Data & Validation:** `pandas 2.3.3`, `numpy 2.5.5`, `pyarrow`, `pydantic 2.14.4`
- **Conversational Analytics:** rule-based NLU and tool planner in pure Python (no external services); optional LLM adapter via `requirements-llm.txt`
- **Frontend & Visualization:** `streamlit 1.52.2`, `plotly 7.2.0`
- **Testing & CI:** `pytest 9.2.0`, Streamlit `AppTest`, GitHub Actions (`.github/workflows/tests.yml`), Docker

---

## 4. Machine Learning Methodology & Validated Results

The Streamlit application **never retrains or alters the model**; it loads the frozen pipeline from `models/retention_pipeline.joblib` and validated metrics from `reports/decision/summary.json`.

### Model Selection (3 Stratified Folds on 52,500 Training Customers)

| Model | CV Average Precision | Fold Std Dev |
|---|---:|---:|
| XGBoost | 0.115 | 0.012 |
| Histogram Gradient Boosting | 0.114 | 0.015 |
| **Logistic Regression (Selected, Unweighted, `C = 1.0`)** | **0.110** | **0.006** |
| Logistic Regression (`class_weight="balanced"`) | 0.106 | 0.006 |
| Random Forest | 0.104 | 0.005 |
| LightGBM | 0.103 | 0.007 |
| Dummy Baseline (Constant `3.20%` Base Rate) | 0.032 | 0.000 |

- **Parsimony rule:** XGBoost's `0.005` point lead over unweighted Logistic Regression is smaller than one fold standard deviation (`0.012`), so unweighted Logistic Regression (`feature_set = "base"`) is selected.
- **Probability calibration:** Post-hoc **Sigmoid (Platt) calibration** achieved the best validation Brier score (`0.02981` vs. `0.02984` isotonic and `0.02982` uncalibrated). Calibrated probabilities are required because expected-value targeting multiplies `churn_probability × margin`; class-weighted scores distort probabilities and cause systematic overspending.
- **Held-out test performance (`30,000` customers):**
  - **Test Average Precision (PR-AUC):** `0.1049` (300-draw bootstrap 95% CI: `0.0904` to `0.1243`) — **3.28×** the `0.0320` random baseline.
  - **Test ROC-AUC:** `0.7381` | **Test Brier Score:** `0.02992` | **Test Log-Loss:** `0.12933`.
  - **Top-decile concentration:** Top `1%` precision `20.3%` (`6.4×` lift); Top `5%` precision `13.1%` (`4.1×` lift); Top `10%` precision `10.7%` (`3.4×` lift, capturing `33.5%` of churners).
- **High-risk threshold definition:** `churn_probability >= 10%` (`~3.1×` the base rate) defines the diagnostic `High` risk tier (`3,998` active customers). Commercial budget allocation uses `expected_incremental_profit > $0` rather than a fixed probability cutoff.

---

## 5. Financial Decision Methodology

### Per-Customer Unit Economics

For customer $i$ with calibrated snapshot churn propensity $p_i$, monthly recurring charge $B_i$, planning horizon $H = 12$ months, contribution margin $m_i$, assumed relative churn-risk reduction $e_i$, and offer cost $c_i$:

- **Annualized Recurring Revenue:** $R_i = H \cdot B_i$
- **Expected Revenue Exposure (At Risk):** $R^{\text{risk}}_i = p_i \cdot R_i$
- **Expected Retained Revenue (Scenario Estimate):** $R^{\text{ret}}_i = R^{\text{risk}}_i \cdot e_i$
- **Expected Incremental Profit:** $\pi_i = R^{\text{risk}}_i \cdot (e_i \cdot m_i) - c_i$
- **Expected ROI:** $\text{ROI}_i = \pi_i / c_i \quad (c_i > 0)$

### Why Revenue-Based and Profit-Based Rankings Coincide Under Uniform Assumptions

Under uniform baseline parameters ($m = 70\%$, $e = 40\%$, $c = \$20$), expected incremental profit simplifies to:

$$\pi_i = 0.28 \cdot R^{\text{risk}}_i - 20$$

Because $0.28 > 0$ is a positive constant and $-20$ is a constant shift, $\pi_i$ is a **strictly increasing affine transformation** of $R^{\text{risk}}_i$. Consequently, ranking by $\pi_i$ and ranking by $R^{\text{risk}}_i$ produce the **exact same ordering** (`500` accounts, `$26,155.66` retained revenue, `$8,308.96` expected profit under a `$10,000` budget). The two strategies diverge under two conditions:

1. **Positive-EV supply saturation:** Only **793** active customers have $\pi_i > 0$ (`$15,860` spend, `$8,857.22` peak profit). Above `$15,860`, **Profit-based** targeting halts spend to prevent losses, whereas **Revenue-based** targeting funds negative-ROI offers.
2. **Heterogeneous segment economics (Advanced Scenario Mode):** RevenueIQ's simulator supports optional tier-level margins $m_s$, offer costs $c_s$, and assumed effectiveness $e_s$ across `Basic`, `Standard`, `Premium`, and `Enterprise`, breaking uniform affine equivalence even at small budgets.

### Does the Prediction Model Beat Contacting the 500 Most Expensive Customers?

| Strategy (500 Active Customers) | Avg Bill | Avg Churn Propensity | Expected Churners | Expected Retained Revenue | $0-Cost Email Margin | $20 Paid-Offer Net Profit | Negative-EV Offers |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ML Profit-Gated (`highest_incremental_profit`)** | $86.51/mo | **14.22%** | **71.1** | **$26,155.66** | **$18,308.96** | **+$8,308.96** | **0** |
| **ML Risk-Only (`highest_churn_probability`)** | $45.36/mo | 26.79% | 133.9 | $14,479.08 | $10,135.35 | +$135.35 | 326 |
| **Most Expensive 500 Customers (No ML Baseline)** | $99.99/mo | **3.18%** | **15.9** | **$7,628.95** | **$5,340.27** | **-$4,659.73** | **426** |

High monthly billing does not imply high churn propensity: the 500 highest-paying accounts average `3.18%` churn (virtually identical to the `3.07%` active base). Using the ML ranker delivers **3.43×** more expected retained revenue (`+$18,526.71`) even for `$0` emails, and prevents a **-$4,659.73** net loss (`+$12,968.69` profit swing) when deploying `$20` retention offers.

### Prediction Horizon vs. Revenue Exposure Horizon Disclosure

`subscription_churn_dataset.csv` is a **single cross-sectional snapshot** without churn timestamps or longitudinal survival windows (`signup_date` has no reference prediction date). Therefore, `churn_probability` estimates **cross-sectional snapshot churn propensity**, whereas `12-month revenue` (`12 × monthly_charges`) represents **annualized recurring billing**. `Expected revenue at risk` is disclosed throughout the UI and Copilot as a propensity-weighted annual revenue exposure index — never as a longitudinally validated 12-month cumulative churn probability.

---

## 6. Intelligent Analytics Copilot: Architecture & Security

- **11 Approved Analytical Tools (`notebooks/src/copilot/tools.py`):**
  1. `get_customer_profile`
  2. `get_customer_churn_prediction`
  3. `get_customer_churn_drivers`
  4. `get_segment_analysis`
  5. `compare_customer_segments`
  6. `get_revenue_at_risk`
  7. `get_high_risk_customers`
  8. `get_retention_priorities`
  9. `simulate_retention_strategy`
  10. `get_model_performance`
  11. `generate_executive_summary`
- **Deterministic Question Understanding (`nlu.py` + `planner.py`):**
  - **Synonyms:** business vocabulary is normalized before planning (e.g., *attrition / cancellations* → churn, *ARR or money at stake* → revenue at risk, *VIPs / big spenders* → most expensive customers, *clients / accounts* → customers, *coupon cost* → offer cost, *spend $15k* → budget of $15,000).
  - **Intent classification:** keyword-scored routing across 10 analytical intents (customer analysis, segment comparison, revenue at risk, high-risk lists, budget optimization, ML-vs-heuristic, strategy methodology, model performance, executive summary, driver analysis), shown in every response's audit badge.
  - **Entity extraction:** customer IDs, plan tiers, contracts, countries, risk tiers, budgets, offer costs, intervention effectiveness, margins, and relative changes ("decreases by 20%").
  - **Conversation context:** follow-ups such as *"what about Enterprise?"*, *"and by contract?"*, *"what if the coupon cost is $35?"*, or *"why are they at risk?"* inherit the previous intent, filters, scenario assumptions, or customer.
  - **Graceful boundaries:** greetings and *"what can you do?"* return a capability guide; off-topic questions (weather, poems) receive a polite scope message with suggested questions instead of a forced analysis.
- **Zero-Hallucination Architecture:** every number, KPI card, Plotly chart, comparison table, and executive recommendation is generated in Python from validated tool outputs. Responses run in ~`270 ms` with no network calls.
- **Optional LLM adapter (separate from the app):** `notebooks/src/copilot/optional_llm.py` can route questions through any OpenAI-compatible endpoint with native tool calling and an ungrounded-dollar-claim check. It is imported lazily, is not used by `app/streamlit_app.py`, and needs `pip install -r requirements-llm.txt`.
- **Security & Privacy:**
  - The deployed app reads no API keys or secrets and makes no external API calls.
  - `guardrails.py` blocks prompt injection, system-prompt extraction, SQL/shell/Python execution, PII requests, unrecorded line items (e.g., CAC), temporal time-series extrapolations, and unproven causal claims.
  - Only aggregated segment summaries and anonymized IDs (`CUST-000001`–`CUST-100000`) are ever serialized in tool payloads.

---

## 7. Application Walkthrough & Screenshots

### Executive Overview
Displays active customer KPIs, propensity-weighted revenue exposure by plan or contract, data-driven executive focus recommendations, interactive customer review rows (preserving session state on click), and the collapsible **Model & Methodology** transparency panel.

![Executive Overview](reports/images/riq_overview.png)

### Customer Explorer
Search across all `100,000` accounts or filter by plan and risk tier, inspect individual snapshot churn propensity, annualized exposure, offer unit economics, and exact **linear SHAP** log-odds drivers without losing Copilot chat state.

![Customer Explorer](reports/images/riq_customer_explorer.png)

### Retention Strategy Simulator
Compare `Profit-based`, `Revenue-based`, `Risk-based`, and `Most Expensive (No ML)` strategies interactively, toggle **Advanced Scenario Mode** for tier-specific margins/costs/effectiveness, and inspect treatment-effect sensitivity from `10%` to `50%`.

![Retention Strategy Simulator](reports/images/riq_strategy_simulator.png)

### Intelligent Analytics Copilot
Presents the recognized intent, a concise executive recommendation first, three grounded KPI cards, inline comparison tables or Plotly charts, financial implications, recommended actions, and an expandable audit section with detailed calculations, assumptions, and JSON tool traces.

![Intelligent Analytics Copilot](reports/images/riq_ai_copilot.png)

---

## 8. Example Copilot Questions

- *"Does the prediction model beat emailing the 500 most expensive customers?"*
- *"Why is customer 43640 likely to churn, and should we prioritize this customer for a retention offer?"*
- *"How should we allocate a $10,000 retention budget, and what happens if intervention effectiveness decreases by 20%?"*
- *"Why do revenue-based and profit-based strategies give the same result under default assumptions?"*
- *"Compare all plan tiers."* → follow up with *"and by contract?"*
- *"Which countries have the most revenue at risk?"*
- *"Give me an executive summary for leadership."*
- *"If we spend $15k, who should we target?"* → *"What if the coupon cost is $35?"* → *"and with 25 percent effectiveness?"*

---

## 9. Automated Validation & Evaluation Results

All automated checks run cleanly on Python 3.12:

- **Pytest Suite (`52 / 52 passed`):**
  - `tests/test_data_validation.py` (7 tests): 100k schema, missing-value isolation (`nps_score` only), ID uniqueness, probability calibration bounds, revenue identity, and invalid-filter bounds.
  - `tests/test_financial_engine.py` (8 tests): unit economics formulas, zero-budget/zero-cost safety, positive-EV gating, budget frontiers, uniform affine equivalence, segment-override divergence, and non-ML expensive-customer baseline math.
  - `tests/test_copilot_tools_and_agent.py` (9 tests): all 11 tool schemas, unapproved-tool rejection, multi-turn customer & scenario context, prompt-injection/SQL/scope guardrails, plus mocked checks of the optional LLM adapter (tool calling, dollar-hallucination interception, error fallback).
  - `tests/test_nlu_and_offline.py` (6 tests): synonym normalization, intent classification, follow-up anchoring, multi-turn segment/scenario/customer follow-ups, graceful off-topic and help handling, and proof that the default Copilot runs with `openai`/`dotenv` imports blocked and a fake API key ignored.
  - `tests/test_consistency_and_regression.py` (3 tests): exact numerical agreement between dashboard functions and Copilot tools, plus regression locks on frozen validation/test PR-AUC, ROC-AUC, Brier score, and saved validation probabilities.
  - `tests/test_streamlit_session_and_ui.py` (2 tests): end-to-end `AppTest` verification that chat history, plan filters, selected customer, budget, and advanced segment mode survive `Details →` clicks and page navigation, plus Model & Methodology disclosure and zero frontend API-key exposure.
  - `tests/test_decisions.py` & `tests/test_offer_policy.py` (16 tests): original frozen campaign policy invariants.
  - `tests/test_eval_suite.py` (1 benchmark gate): enforces 100% pass rate on the Copilot evaluation benchmark.
- **Copilot Evaluation Benchmark (`scripts/evaluate_copilot.py` — `49 / 49 passed`, `100.0%`):**
  - Evaluates 49 single-turn, multi-turn follow-up, synonym/paraphrase, financial stress-test, ML-vs-heuristic, methodology, edge-case, off-topic, and adversarial guardrail prompts (~`273 ms/query` average; full report saved to `reports/evaluation/copilot_eval_results.json`).

---

## 10. Installation, Secrets & Public Deployment

### Local Setup (Python 3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ci.txt   # runtime + training + test dependencies

# Run automated tests and 49-question evaluation suite
PYTHONPATH=notebooks pytest -v
PYTHONPATH=notebooks python scripts/evaluate_copilot.py

# Launch RevenueIQ
streamlit run app/streamlit_app.py
```

### Docker Deployment

```bash
docker build -f deploy/Dockerfile -t revenueiq .
docker run -p 8501:8501 revenueiq
```

### Free Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`data/subscription_churn_dataset.csv` is synthetic and non-confidential; `.env` is gitignored).
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, select the repository and branch, and set the main file path to `app/streamlit_app.py`.
3. Under **Advanced settings**, select Python `3.12`. No secrets or environment variables are needed.
4. Deploy. Streamlit Cloud installs the lean runtime `requirements.txt` (no training, test, or LLM packages).

### Static Product Showcase (GitHub Pages)

`docs/` contains a static, dependency-free showcase page built from validated project results (`scripts/build_showcase_data.py`). Publish it via **Settings → Pages → Deploy from a branch → `main` / `docs`**. See [`docs/README.md`](docs/README.md).

### Optional LLM Adapter (not required)

The `notebooks/src/copilot/optional_llm.py` adapter is kept separately for experimentation with OpenAI-compatible endpoints. It is not used by the app:

```bash
pip install -r requirements-llm.txt
cp .env.example .env   # then set OPENAI_API_KEY, OPENAI_BASE_URL, REVENUEIQ_LLM_MODEL
PYTHONPATH=notebooks python scripts/verify_llm_connection.py
```

---

## 11. Assumptions & Limitations

- **Synthetic cross-sectional snapshot:** The dataset has no churn timestamps or longitudinal monthly history; random stratified splitting (`52.5% / 17.5% / 30.0%`) is not temporal point-in-time validation, and the test partition was inspected in earlier study iterations.
- **Scenario assumptions are not causal uplift:** Intervention effectiveness (`40%` uniform default or tier-level overrides), contribution margin (`70%`), and offer cost (`$20`) are configurable scenario inputs — not measured treatment effects. Detecting a `2` percentage-point absolute churn reduction (`18.6%` to `16.6%`) at `80%` power (`alpha = 0.05`) requires approximately **5,689** targeted accounts per arm in a 50/50 randomized holdout experiment.
- **Observational feature timing:** `cancellation_page_visits` is retained because dropping it reduces CV Average Precision by more than one fold standard deviation (`0.115` to `0.098`), but the snapshot does not record whether visits preceded cancellation intent. SHAP values describe log-odds contributions inside the ranker, not causal effects.
- **Session scope:** State persists across all page switches and customer `Details →` interactions within a browser tab session; refreshing the browser tab starts a new Streamlit session by design.
