# MLE Case Study 5: Bias Audit of a Hiring Algorithm

A student project demonstrating demographic bias auditing in a synthetic hiring classifier using Logistic Regression, IBM AI Fairness 360 (AIF360), and SHAP.

## Dataset
`hiring.csv` contains 1,000 synthetic records:
- `gender`: 0 = Female, 1 = Male (protected attribute)
- `education`: encoded education level
- `experience`: years of experience
- `skills`: synthetic skills score
- `hired`: 0 = Not hired, 1 = Hired (target)

This is synthetic educational data, not real applicant data.

## Methods
1. Logistic Regression classifier
2. Fairness metrics: Statistical Parity Difference, TPR Difference, FPR Difference, Average Odds Difference, and Disparate Impact
3. Reweighing (pre-processing)
4. Equalized Odds Post-processing (fitted on validation data)
5. SHAP global and individual explanations

## Run
Use Python 3.10/3.11 where possible:

```bash
pip install -r requirements.txt
python bias_audit.py
```

Keep `hiring.csv` and `bias_audit.py` in the same folder. If AIF360 installation has issues locally, Google Colab is an alternative.

## Output files
The script generates:
- `fairness_comparison.csv`
- `fairness_comparison.png`
- `shap_summary.png`
- `shap_individual.png`

## Interpreting metrics
- Statistical Parity Difference: closer to 0 means similar selection rates.
- TPR Difference and FPR Difference: closer to 0 means closer group error rates.
- Average Odds Difference: closer to 0 is desirable.
- Disparate Impact: closer to 1 means similar selection rates.

Equalized Odds requires both TPR and FPR parity; Average Odds Difference is only a summary measure.

## Limitations
The dataset is synthetic. Mitigation does not guarantee every fairness metric will improve. Results must be measured and interpreted carefully; this demonstration is not suitable for real hiring decisions.
