# Customer Churn Prediction System

A Python machine learning project for exploring telecom customer churn, comparing
Logistic Regression and Random Forest, and serving retention-risk predictions
through Streamlit and FastAPI.

## Getting started

Use Python 3.11 or 3.12. From the project directory in your VS Code terminal:

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m churn.cli train
streamlit run dashboard.py
```

Open the URL printed by Streamlit (usually http://localhost:8501). The dashboard
also trains the bundled synthetic dataset in memory when no saved model exists.
The training command saves a local model bundle and evaluation report under
`artifacts/`. Retrain after changing the dataset or dependencies.

To run the API in another activated terminal:

```bash
uvicorn churn.api:app --reload
```

Visit http://localhost:8000/docs for interactive API documentation.
`GET /health` checks service availability, `GET /metrics` returns held-out
metrics, and `POST /predict` accepts a customer and an optional model name.

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"customer":{"contract_type":"Month-to-month","monthly_charges":85,"tenure_months":6,"support_tickets":3,"internet_service":"Fiber optic","payment_method":"Electronic check","auto_pay":"No","late_payments":2},"model":"Logistic Regression"}'
```

## Workflow

- **Preprocessing** validates the schema and removes duplicate rows. Numeric
  features are median-imputed and scaled, and categorical features are
  most-frequent-imputed and one-hot encoded. All transformations are fitted
  on training data within scikit-learn pipelines.
- **Exploration** includes churn rates, distributions, missing values and
  customer records in the dashboard.
- **Training** uses a reproducible stratified 75/25 train/test split.
  A validation split within the training set selects the default model by
  ROC-AUC. Both models are refitted on the training set and evaluated on the
  held-out test set using accuracy, precision, recall, F1 and ROC-AUC.
- **Prediction** returns a probability, risk tier and suggested follow-up.
  The tiers are low below 40%, medium from 40% to below 70%, and high at 70% or above.
- **Comparison** displays metrics and ROC curves. Global feature weights are
  aggregated from absolute standardized logistic coefficients or forest
  impurity importance. They are not individual explanations.

## Data

`data/customers.csv` contains 3,000 **synthetic** telecom records generated
with a fixed seed. The labels are simulated and do not represent actual
customers or production model results. Regenerate it with:

```bash
python -m churn.cli generate --rows 3000
```

For your own labeled data, use the CSV columns in the sample file. The target
`churn` must be 0 or 1. `customer_id` is optional and excluded from training.
The eight input fields and accepted categories are defined in `churn/data.py`.
Numeric inputs must be nonnegative. Upload a labeled CSV in the sidebar to
train and explore it for the current dashboard session, or run:

```bash
python -m churn.cli train --data path/to/customers.csv
```

The CLI replaces the default local model bundle, which the API and dashboard
load on startup. Use `--output path/to/models.joblib` to save elsewhere.
Only load trusted model files. Custom uploads stay in the Streamlit session
and do not update the API model.

## Docker

```bash
docker compose up --build
```

The dashboard is available at http://localhost:8501 and the API at
http://localhost:8000. Containers train the bundled demo data in memory on
first use unless a trusted model bundle is included in the image.

## Tests

```bash
python -m pytest -q
```

## Project layout

```text
churn/data.py       Data generation and validation
churn/modeling.py   Pipelines, evaluation and inference
churn/schemas.py    Request and response validation
churn/api.py        FastAPI endpoints
churn/cli.py        Data and training commands
dashboard.py        Streamlit interface
data/               Synthetic sample data
tests/              Automated tests
```

## Deployment considerations

This is an educational baseline. Before production use, validate on real,
representative and time-separated data, reserve a separate validation set for
model selection, assess calibration and subgroup performance, and review
retention actions with support staff. Add authentication, access controls,
monitoring, rate limits and secure handling of customer data before exposing
the API or dashboard publicly. Azure Container Apps or another container host
can run the Docker image with appropriate configuration.
