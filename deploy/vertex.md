# Google Cloud sketch

This file is a deployment sketch. The project has not been deployed to Vertex AI, and no billable resource was created.

## What would run where

- Customer snapshots live in Cloud Storage as CSV or Parquet. BigQuery is optional if a later warehouse table has the same columns.
- A Vertex AI custom job runs `PYTHONPATH=notebooks python -m src.study` and writes `models/retention_pipeline.joblib` plus `reports/decision/` back to a bucket.
- The same job can be a Vertex AI Pipeline component. The pipeline has two steps: train, then batch-score a file that has no churn column through `scripts/infer.py`.
- The saved pipeline can be registered in Model Registry. An online endpoint is optional and should stay scaled to zero until someone accepts the cost.
- The Streamlit app stays a separate Cloud Run service that reads the artifacts. It does not train.

## Identity and cost

Use a service account that can read the training bucket and write the artifact bucket. Do not put keys in the repository. The local app does not need that account.

Delete the custom job, the endpoint, and the bucket when the experiment is over. A persistent endpoint is the part that keeps charging.

## What is true today

Training, scoring, tests, and the Streamlit app run on a local machine. Cloud logging, drift alerts, and a live endpoint are not connected.
