"""Logistic regression that estimates probability of default."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["age", "annual_income", "credit_score", "loan_amount", "term_months", "existing_debt_ratio", "loan_to_income"]
CAT = ["employment", "loan_purpose", "region"]

def train(apps: pd.DataFrame):
    d = apps[apps.status == "Approved"]
    xtr, xte, ytr, yte = train_test_split(d[NUM + CAT], d.defaulted.astype(int), test_size=.25, random_state=1, stratify=d.defaulted)
    model = make_pipeline(
        ColumnTransformer([("n", StandardScaler(), NUM), ("c", OneHotEncoder(handle_unknown="ignore"), CAT)]),
        LogisticRegression(max_iter=1000))
    model.fit(xtr, ytr)
    return model, roc_auc_score(yte, model.predict_proba(xte)[:, 1])
