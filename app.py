from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src import generate_data
from src.model import train

st.set_page_config(page_title="CreditRisk 360", layout="wide")

@st.cache_data
def load():
    if not (generate_data.DATA / "repayments.csv").exists():
        generate_data.main()
    a = pd.read_csv(generate_data.DATA / "applications.csv", parse_dates=["application_date"])
    p = pd.read_csv(generate_data.DATA / "repayments.csv")
    a["score_band"] = pd.cut(a.credit_score, [0, 600, 650, 700, 750, 900], labels=["≤600", "601–650", "651–700", "701–750", "750+"]).astype(str)
    a["income_band"] = pd.qcut(a.annual_income, 4, labels=["Low", "Lower-mid", "Upper-mid", "High"]).astype(str)
    a["age_group"] = pd.cut(a.age, [20, 30, 40, 50, 65], labels=["21–30", "31–40", "41–50", "51–64"]).astype(str)
    return a, p

@st.cache_resource
def get_model(a):
    return train(a)

apps, pays = load()
model, auc = get_model(apps)

st.title("CreditRisk 360")
f = apps
for col, label in [("region", "Region"), ("loan_purpose", "Loan purpose"), ("employment", "Employment")]:
    picked = st.sidebar.multiselect(label, sorted(apps[col].unique()))
    if picked:
        f = f[f[col].isin(picked)]
ok = f[f.status == "Approved"]
if ok.empty:
    st.warning("No approved loans match these filters. Remove a filter to continue.")
    st.stop()

k = st.columns(5)
k[0].metric("Applications", f"{len(f):,}")
k[1].metric("Approval rate", f"{len(ok)/len(f):.1%}")
k[2].metric("Default rate", f"{ok.defaulted.mean():.1%}")
k[3].metric("Disbursed", f"₹{ok.loan_amount.sum()/1e7:,.1f} Cr")
k[4].metric("Amount in default", f"₹{ok[ok.defaulted == 1].loan_amount.sum()/1e7:,.1f} Cr")

def show(fig, where=st):
    where.plotly_chart(fig, width="stretch")

t1, t2, t3, t4, t5 = st.tabs(["Approvals", "Borrowers and defaults", "Repayments", "High-risk segments", "Risk calculator"])

with t1:
    m = f.groupby(f.application_date.dt.strftime("%Y-%m")).agg(applications=("loan_id", "size"), approval_rate=("status", lambda s: (s == "Approved").mean())).reset_index()
    show(px.bar(m, x="application_date", y="applications", title="Applications per month"))
    show(px.line(m, x="application_date", y="approval_rate", title="Approval rate per month"))
    g = f.groupby("loan_purpose").status.apply(lambda s: (s == "Approved").mean()).reset_index(name="approval_rate")
    show(px.bar(g, x="loan_purpose", y="approval_rate", title="Approval rate by purpose"))

with t2:
    cols = st.columns(2)
    for i, c in enumerate(["score_band", "income_band", "age_group", "employment", "loan_purpose", "region"]):
        g = ok.groupby(c).defaulted.mean().reset_index(name="default_rate")
        show(px.bar(g, x=c, y="default_rate", title=f"Default rate by {c.replace('_', ' ')}", color_discrete_sequence=["#B4443C"]), cols[i % 2])

with t3:
    p = pays[pays.loan_id.isin(ok.loan_id)].copy()
    p["bucket"] = pd.cut(p.days_late, [-1, 0, 30, 60, 90, 999], labels=["On time", "1–30 days", "31–60", "61–90", "90+"]).astype(str)
    show(px.bar(p.bucket.value_counts().reset_index(), x="bucket", y="count", title="Installments by days past due"))
    trend = p.assign(late=p.days_late > 0).groupby("installment_no").late.mean().reset_index()
    show(px.line(trend, x="installment_no", y="late", title="Share of late payments by installment number"))

with t4:
    min_n = st.slider("Minimum loans in a segment", 20, 200, 50)
    seg = ok.groupby(["score_band", "employment", "loan_purpose"]).agg(loans=("loan_id", "size"), default_rate=("defaulted", "mean"), exposure=("loan_amount", "sum")).reset_index()
    seg = seg[seg.loans >= min_n].sort_values("default_rate", ascending=False)
    st.dataframe(seg.head(15).style.format({"default_rate": "{:.1%}", "exposure": "₹{:,.0f}"}), width="stretch", hide_index=True)
    st.download_button("Download segments CSV", seg.to_csv(index=False), "risk_segments.csv")

with t5:
    st.caption(f"Logistic regression, test ROC-AUC {auc:.2f}. Trained on synthetic data, for learning only.")
    c1, c2 = st.columns(2)
    row = {
        "age": c1.slider("Age", 21, 64, 32),
        "annual_income": c1.number_input("Annual income (₹)", 100000, 10000000, 600000, 50000),
        "credit_score": c1.slider("Credit score", 300, 900, 680),
        "loan_amount": c1.number_input("Loan amount (₹)", 10000, 10000000, 400000, 10000),
        "term_months": c2.selectbox("Term (months)", [12, 24, 36, 60], 2),
        "existing_debt_ratio": c2.slider("Existing debt ratio", 0.0, 1.0, 0.3),
        "employment": c2.selectbox("Employment type", sorted(apps.employment.unique())),
        "loan_purpose": c2.selectbox("Purpose", sorted(apps.loan_purpose.unique())),
        "region": c2.selectbox("Applicant region", sorted(apps.region.unique())),
    }
    row["loan_to_income"] = row["loan_amount"] / row["annual_income"]
    pd_ = model.predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Probability of default", f"{pd_:.1%}")
    st.write("Risk level:", "Low" if pd_ < .08 else "Medium" if pd_ < .2 else "High")
