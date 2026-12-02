# Portuguese Bank Marketing: Term Deposit Prediction

Predicting which customers will subscribe to a term deposit after a direct phone-marketing campaign by a Portuguese bank (May 2008 – Nov 2010), plus data-driven suggestions for the marketing team.

**Domain:** Finance / Banking  |  **Project:** PRCP-1000 Capstone

## Problem
1. **Task 1:** complete data analysis (EDA) report
2. **Task 2:** predictive model to identify customers likely to subscribe
3. **Task 3:** recommendations for the bank's marketing team

Also included: a model comparison report and a challenges report.

## Dataset
- `bank-additional-full.csv`: 41,188 customers, 21 features (semicolon separated)
- Source: [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- Target `y`: has the client subscribed to a term deposit? (~11% yes, so heavily imbalanced)
- The CSV is not included in this repo. Download it and place it next to the notebook.

## Approach
- **EDA:** data quality checks, hidden missing values (`unknown`), outliers, subscription rate by job / month / contact type, correlation and multicollinearity
- **Leakage handling:** `duration` removed, since it is only known after the call ends
- **Feature engineering:** `previously_contacted` flag; `pdays = 999` code cleaned
- **Imbalance:** stratified split, class weights, metrics suited to imbalance (ROC-AUC, PR-AUC, recall, F1)
- **Models compared:** Logistic Regression, Decision Tree, Random Forest, Hist Gradient Boosting (5-fold stratified CV)
- **Final model:** tuned Hist Gradient Boosting, with decision threshold chosen on out-of-fold predictions
- **Business view:** permutation feature importance and a lift/gain table

## Results
| Metric | Value |
|---|---|
| ROC-AUC (test) | _add your value_ |
| PR-AUC (test) | _add your value_ |
| Top 20% of scored customers capture | _add your value_ % of subscribers |

## Key findings
- Students and retired customers convert best; blue-collar and services convert worst
- March, September, October and December have the highest success rates, despite low call volume
- Customers with a previously successful campaign convert far above average
- Cellular contact outperforms landline; success drops as the number of contacts rises
- Macro-economic indicators (e.g. euribor 3-month rate) are among the strongest drivers

## Recommendations for the marketing team
1. Use the model to prioritise the call list (highest probability first)
2. Shift effort to high-conversion months and prefer cellular contact
3. Cap contacts at about 3–5 per customer
4. Target warm segments (previous success, students, retired)
5. A/B test model-prioritised calling against the current process

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib notebook
jupyter notebook
```
1. Put `bank-additional-full.csv` in the same folder as the notebook
2. Open `PRCP-1000-Portuguese-Bank-Marketing.ipynb`
3. Run **Kernel → Restart & Run All**

The notebook saves the trained model to `bank_term_deposit_model.joblib`.

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter
