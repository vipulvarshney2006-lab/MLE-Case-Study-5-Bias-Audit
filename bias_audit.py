import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import EqOddsPostprocessing

# 1. Load data
df = pd.read_csv("hiring.csv")
print(df.head())
print(df.isnull().sum())

X = df[["gender", "education", "experience", "skills"]]
y = df["hired"]

# 2. Train/test split (test set stays untouched until evaluation)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def make_aif(X_part, y_part):
    data = X_part.copy()
    data["hired"] = np.asarray(y_part).ravel()
    return BinaryLabelDataset(
        df=data, label_names=["hired"],
        protected_attribute_names=["gender"],
        favorable_label=1, unfavorable_label=0
    )

def fairness_report(y_true, y_pred, X_part):
    actual = make_aif(X_part, y_true)
    predicted = make_aif(X_part, y_pred)
    metric = ClassificationMetric(
        actual, predicted,
        unprivileged_groups=[{"gender": 0}],
        privileged_groups=[{"gender": 1}]
    )
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Statistical Parity Difference": metric.statistical_parity_difference(),
        "TPR Difference": metric.true_positive_rate_difference(),
        "FPR Difference": metric.false_positive_rate_difference(),
        "Average Odds Difference": metric.average_odds_difference(),
        "Disparate Impact": metric.disparate_impact()
    }

# 3. Baseline model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)
before = fairness_report(y_test, pred, X_test)
print("\nBefore mitigation:")
print(pd.Series(before).round(3))

# 4. Separate validation set for post-processing
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

# 5. Reweighing
fit_data = make_aif(X_fit, y_fit)
rw = Reweighing(
    unprivileged_groups=[{"gender": 0}],
    privileged_groups=[{"gender": 1}]
)
weighted_data = rw.fit_transform(fit_data)

model_rw = LogisticRegression(max_iter=1000)
model_rw.fit(X_fit, y_fit, sample_weight=weighted_data.instance_weights)

pred_rw = model_rw.predict(X_test)
after_rw = fairness_report(y_test, pred_rw, X_test)
print("\nAfter Reweighing:")
print(pd.Series(after_rw).round(3))

# 6. Equalized Odds post-processing (fit on validation data)
val_pred = model_rw.predict(X_val)
val_true_aif = make_aif(X_val, y_val)
val_pred_aif = make_aif(X_val, val_pred)

eq = EqOddsPostprocessing(
    unprivileged_groups=[{"gender": 0}],
    privileged_groups=[{"gender": 1}],
    seed=42
)
eq.fit(val_true_aif, val_pred_aif)

test_pred_aif = make_aif(X_test, pred_rw)
pred_eq = eq.predict(test_pred_aif).labels.ravel().astype(int)
after_eq = fairness_report(y_test, pred_eq, X_test)
print("\nAfter Equalized Odds:")
print(pd.Series(after_eq).round(3))

# 7. Compare metrics
results = pd.DataFrame(
    [before, after_rw, after_eq],
    index=["Before Mitigation", "After Reweighing", "After Equalized Odds"]
)
print("\nComparison:")
print(results.round(3))
results.to_csv("fairness_comparison.csv")
results.plot(kind="bar", figsize=(13, 6))
plt.title("Hiring Model Fairness Comparison")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("fairness_comparison.png", dpi=150)
plt.show()

# 8. SHAP explanation for reweighed model
explainer = shap.LinearExplainer(model_rw, X_fit)
shap_values = explainer(X_test)
shap.summary_plot(shap_values.values, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()

shap.plots.waterfall(shap_values[0], show=False)
plt.tight_layout()
plt.savefig("shap_individual.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nBias audit completed.")
