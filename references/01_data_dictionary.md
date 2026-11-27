# Data dictionary

Source file: `data/subscription_churn_dataset.csv`. 100,000 rows, one per customer, and 37 columns. The only column with missing values is `nps_score` (30,039 missing).

| Column name | Description | Data type |
|-------------|-------------|-----------|
| `customer_id` | Unique customer identifier, for example `CUST-000001` | Text (ID) |
| `signup_date` | Date the customer signed up, `YYYY-MM-DD` | Date |
| `age` | Customer age in years, 18 to 70 | Numeric |
| `gender` | `Female`, `Male`, `Non-Binary`, `Prefer Not to Say` | Categorical |
| `country` | `Australia`, `Canada`, `Germany`, `India`, `United Kingdom`, `United States` | Categorical |
| `tenure_months` | Months on the plan, from 1 to 60. Not calculated from the signup date. | Numeric |
| `contract_type` | `Monthly`, `Quarterly`, `Annual` | Categorical |
| `logins_per_month` | Average number of logins per month, 5 to 45 | Numeric |
| `last_login_days_ago` | Days since the last login, 0 to 116 | Numeric |
| `avg_session_duration_min` | Average session length in minutes, 0.4 to 130 | Numeric |
| `feature_usage_score` | Product feature usage score, 0 to 93.8 | Numeric |
| `activity_trend` | Direction of recent activity: `Declining`, `Stable`, `Increasing` | Categorical |
| `primary_device` | `Desktop`, `Mobile`, `Tablet`, `Multi-Device` | Categorical |
| `has_downloaded_content` | 1 if the customer downloaded content, 0 otherwise | Binary |
| `subscription_tier` | `Basic`, `Standard`, `Premium`, `Enterprise` | Categorical |
| `monthly_charges` | Monthly price paid, 6.99 to 99.99 | Numeric |
| `discount_percentage` | Discount applied: 0, 10, 20, or 30 | Numeric |
| `total_revenue` | Total revenue from the customer, 6.99 to 5,999.40 | Numeric |
| `payment_method` | `Credit Card`, `Debit Card`, `Direct Debit`, `PayPal`, `UPI / NetBanking` | Categorical |
| `payment_failures_count` | Number of failed payments, 0 to 5 | Numeric |
| `auto_renew` | 1 if auto-renew is on, 0 otherwise | Binary |
| `support_tickets_opened` | Number of support tickets opened, 0 to 10 | Numeric |
| `avg_resolution_time_hours` | Average ticket resolution time in hours, 1 to 120 | Numeric |
| `unresolved_tickets` | Number of unresolved tickets, 0 to 5 | Numeric |
| `complaints_filed` | Number of complaints filed, 0 to 5 | Numeric |
| `csat_score` | Customer satisfaction score, 1 to 5 | Numeric |
| `emails_sent_last_30d` | Marketing emails sent in the last 30 days, 0 to 22 | Numeric |
| `email_open_rate_pct` | Email open rate in percent, 0.4 to 98.3 | Numeric |
| `email_click_rate_pct` | Email click rate in percent, 0 to 69.6 | Numeric |
| `nps_score` | Net Promoter Score answer, 1 to 10. Missing for 30,039 customers | Numeric |
| `survey_completed` | 1 if the customer completed the survey, 0 otherwise | Binary |
| `survey_feedback_sentiment` | `Very Negative`, `Negative`, `Neutral`, `Positive`, `Very Positive`, `No Response` | Categorical |
| `product_feedback_score` | Product feedback score, 1 to 5 | Numeric |
| `cancellation_page_visits` | Visits to the cancellation page, 0 to 4 | Numeric |
| `promotional_opt_in` | 1 if the customer opted in to promotions, 0 otherwise | Binary |
| `referrals_made` | Number of referrals made, 0 to 7 | Numeric |
| `churn` | Target. 1 if the customer churned, 0 otherwise | Binary |
