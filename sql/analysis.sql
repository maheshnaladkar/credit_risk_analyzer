-- 1. Monthly approval trend
SELECT strftime('%Y-%m', application_date) AS month, COUNT(*) AS applications,
       ROUND(AVG(status='Approved'),3) AS approval_rate
FROM applications GROUP BY month ORDER BY month;

-- 2. High-risk segments
SELECT employment, loan_purpose, COUNT(*) AS loans, ROUND(AVG(defaulted),3) AS default_rate
FROM applications WHERE status='Approved'
GROUP BY employment, loan_purpose HAVING loans >= 50 ORDER BY default_rate DESC LIMIT 10;

-- 3. Repayment behaviour: defaulted vs performing
SELECT a.defaulted, COUNT(*) AS installments, ROUND(AVG(r.days_late>0),3) AS late_share,
       ROUND(AVG(r.days_late),1) AS avg_days_late
FROM repayments r JOIN applications a USING(loan_id) GROUP BY a.defaulted;
