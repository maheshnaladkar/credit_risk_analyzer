"""Creates synthetic loan applications and repayments (no real customer data)."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

def main(n=8000, seed=42):
    r = np.random.default_rng(seed)
    DATA.mkdir(exist_ok=True)
    a = pd.DataFrame({
        "loan_id": np.arange(1, n + 1),
        "application_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(r.integers(0, 1095, n), "D"),
        "age": r.integers(21, 65, n),
        "employment": r.choice(["Salaried", "Self-employed", "Business", "Unemployed"], n, p=[.55, .22, .18, .05]),
        "annual_income": r.lognormal(13.3, .5, n).round(-3),
        "credit_score": r.normal(690, 75, n).clip(300, 900).astype(int),
        "loan_purpose": r.choice(["Home", "Auto", "Personal", "Education", "Business"], n),
        "loan_amount": r.lognormal(12.9, .7, n).round(-3),
        "term_months": r.choice([12, 24, 36, 60], n),
        "existing_debt_ratio": r.beta(2, 5, n).round(3),
        "region": r.choice(["North", "South", "East", "West"], n),
    })
    a["loan_to_income"] = (a.loan_amount / a.annual_income).round(3)
    risk = (-(a.credit_score - 690) / 60 + 2.5 * (a.existing_debt_ratio - .28)
            + .7 * (a.loan_to_income - .7) + 1.2 * (a.employment == "Unemployed")
            + .3 * (a.employment == "Self-employed"))
    approve_p = 1 / (1 + np.exp(1.5 * (risk - 1)))
    a["status"] = np.where(r.random(n) < approve_p, "Approved", "Rejected")
    default_p = 1 / (1 + np.exp(-(risk - 2.2)))
    ok = a.status == "Approved"
    a["defaulted"] = np.where(ok, (r.random(n) < default_p).astype(float), np.nan)

    rows = []
    for x in a[ok].itertuples():
        emi = round(x.loan_amount * 1.12 / x.term_months, 2)
        for m in range(1, min(x.term_months, 12) + 1):
            late = r.random() < (.35 if x.defaulted else .06)
            days = int(r.integers(1, 120 if x.defaulted else 45)) if late else 0
            rows.append((x.loan_id, m, emi, days))
    p = pd.DataFrame(rows, columns=["loan_id", "installment_no", "emi", "days_late"])

    a.to_csv(DATA / "applications.csv", index=False)
    p.to_csv(DATA / "repayments.csv", index=False)
    db = sqlite3.connect(DATA / "creditrisk.db")
    a.to_sql("applications", db, if_exists="replace", index=False)
    p.to_sql("repayments", db, if_exists="replace", index=False)
    db.close()
    print(f"Created {len(a)} applications and {len(p)} repayments in {DATA}")

if __name__ == "__main__":
    main()
