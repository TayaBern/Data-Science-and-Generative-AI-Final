# Does the cost-based cut-off (0.81, chosen in extra_checks.py) change the age gap?
# Test set already used, so illustrative.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
df = pd.read_csv("../materials/ds/loan_data.csv")
X, y = df.drop(columns="loan_status"), df.loan_status
a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=4567, stratify=y)
p = GradientBoostingClassifier(n_estimators=80, random_state=4567).fit(a, ya).predict_proba(b)[:, 1]
rng = np.random.default_rng(1)
for q in (0.5, 0.81):
    for n, z in {"under 25": b.age < 25, "50 and over": b.age >= 50}.items():
        w = (p < q)[(z & (yb == 1)).values]
        boot = [rng.choice(w, len(w)).mean() for _ in range(1000)]
        print(f"cut-off {q} {n:12s} label-1 applicants {len(w):4d} wrongly refused {w.mean():.3f} (95% bootstrap {np.quantile(boot,.025):.3f} to {np.quantile(boot,.975):.3f})")
