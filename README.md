# Explainable Authentication Threat Detection

A small starter project containing:
- Random Forest supervised classifier
- Isolation Forest unsupervised anomaly detector
- SHAP explanations for Random Forest predictions
- 500-row synthetic authentication dataset

## Run on macOS

Install Python 3.11 or 3.12 from https://www.python.org/downloads/macos/

Open Terminal in this folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py --csv synthetic_authentication_login_500.csv
```

Training creates an `outputs/` folder containing a saved model, evaluation summary,
and SHAP summary plot.

## Score and explain one login

```bash
python predict_login.py --hour 2 --device Android_Phone --country India --failed 5 --new-device 1 --ip-change 1 --geo-km 700 --hours-since-last 3 --account-age-days 120
```

## Upload to GitHub

This ZIP includes source code, requirements, README and the CSV. Train the model locally
after extracting it; the trained `.joblib` model is created in `outputs/`.

## Research limitations

The included 500 records are synthetic and the labels are rule-generated. Do not claim
real-world threat-detection performance from this dataset. `event_id`, `user_id`,
`ip_address`, `threat_type` and `explanation_hint` are intentionally excluded from
model features to reduce identifier memorization and target leakage. SHAP reports
model feature contributions, not causation.
