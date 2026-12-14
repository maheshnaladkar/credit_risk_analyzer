# CreditRisk 360 – Banking Risk & Loan Default Analytics

## Run
Needs Python 3.10+.
- Windows: double-click `run.bat`
- Mac/Linux: `sh run.sh`
- Manual: `pip install -r requirements.txt`, then `python -m streamlit run app.py`

Open http://localhost:8501

## Structure
- `app.py` – dashboard (approvals, defaults, repayments, segments, risk calculator)
- `src/generate_data.py` – synthetic data, saved as CSV and SQLite
- `src/model.py` – default prediction model
- `sql/analysis.sql` – SQL analysis (run on `data/creditrisk.db`)

## Note
All data is synthetic. Patterns reflect the rules used to generate it, not real banking behaviour.
Defaults are simulated outcomes; repayment history covers up to the first 12 installments.
