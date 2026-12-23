# Extra checks on the Week 7 loan data.
# Choices (leaf size, model, threshold) use five-fold cross-validation on the training data only.
# The test set is used once at the end, to report the chosen comparisons.
import time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
t = time.time()
df = pd.read_csv("../materials/ds/loan_data.csv")
X, y = df.drop(columns="loan_status"), df.loan_status
k = df.defaults_on_file > 0
print("LABEL: default on file", int(k.sum()), "of which status 1:", int(df.loan_status[k].sum()))
r = df.payment_to_income_ratio / df.loan_to_income_ratio.replace(0, np.nan)
print("RATIO: payment/loan ratio quantiles 1%, 50%, 99%:", r.quantile([.01, .5, .99]).round(3).tolist(),
      "interest rate range", df.interest_rate.min(), df.interest_rate.max())
a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=4567, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=4567)
logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=4567))
gb = lambda: GradientBoostingClassifier(n_estimators=80, random_state=4567)
rf = lambda leaf: RandomForestClassifier(100, min_samples_leaf=leaf, random_state=4567, n_jobs=1)
print("\nCROSS-VALIDATION on 40,000 training rows (mean, sd of 5 folds)")
for n, m in {"logistic": logit(), "forest": rf(1), "forest leaf 20": rf(20), "boosting": gb()}.items():
    s = cross_validate(m, a, ya, cv=cv, n_jobs=5, return_train_score=True, scoring=["accuracy", "roc_auc"])
    print(f"{n:15s} train acc {s['train_accuracy'].mean():.4f}  validation acc {s['test_accuracy'].mean():.4f} (sd {s['test_accuracy'].std():.4f})  AUC {s['test_roc_auc'].mean():.4f}")
print("\nTHRESHOLD chosen on cross-validated training predictions, if a false 1 costs c times a false 0 (assumed ratios)")
g = gb().fit(a, ya); l = logit().fit(a, ya)
grid = np.round(np.arange(.05, .96, .01), 2)
oof = cross_val_predict(gb(), a, ya, cv=cv, method="predict_proba", n_jobs=5)[:, 1]
pt = g.predict_proba(b)[:, 1]
for c in (1, 5, 10):
    cost = [c * ((oof >= q) & (ya == 0)).sum() + ((oof < q) & (ya == 1)).sum() for q in grid]
    q = grid[int(np.argmin(cost))]
    print(f"cost ratio {c}: threshold {q}  test false 1s {int(((pt>=q)&(yb==0)).sum())}  false 0s {int(((pt<q)&(yb==1)).sum())}")
print("\nTEST SET (10,000 rows)")
bands = {"under 25": (b.age < 25), "50 and over": (b.age >= 50)}
def report(n, p):
    f1, f0 = int(((p == 1) & (yb == 0)).sum()), int(((p == 0) & (yb == 1)).sum())
    fnr = {q: round(float((p[(z & (yb == 1)).values] == 0).mean()), 3) for q, z in bands.items()}
    pr = {q: round(float(p[z.values].mean()), 3) for q, z in bands.items()}
    print(f"{n:32s} acc {(p == yb).mean():.4f} false 1s {f1} false 0s {f0} | wrong 0 rate {fnr} | predicted 1 rate {pr}")
report("logistic", l.predict(b)); report("boosting", g.predict(b))
print("actual status 1 rate by age", {q: round(float(yb[z].mean()), 3) for q, z in bands.items()})
for d in (["age"], ["age", "credit_history_years", "years_employed"]):
    report("boosting without " + str(len(d)) + " field(s)", gb().fit(a.drop(columns=d), ya).predict(b.drop(columns=d)))
auto = (pt > .9) | (pt < .1); p = (pt >= .5).astype(int)
print("auto-decided above 90% or below 10%:", int(auto.sum()), "disagreeing with label:", int(((p != yb) & auto).sum()))
c = pd.Series(l[-1].coef_[0], X.columns).round(2)
print("\nlogistic coefficients (standardised):", c.to_dict())
c = logit().fit(a.drop(columns="payment_to_income_ratio"), ya)
print("without duplicate ratio:", dict(zip(a.drop(columns="payment_to_income_ratio").columns, c[-1].coef_[0].round(2))))
print("seconds", round(time.time() - t, 1))
