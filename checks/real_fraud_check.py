# Do the ranking results from artificial data hold on real transactions?
# Data: ULB credit card fraud set (Dal Pozzolo et al., 2015), two days of real European card payments, 2013.
# Design fixed before running: drop exact duplicates, train on day 1, test on day 2, budgets of 100 and 500 items, five seeds.
# File not included: see README.
import sys
import numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../materials/fraud/creditcard.csv").drop_duplicates()
tr, te = d[d.Time < 86400], d[d.Time >= 86400]
cols = [c for c in d if c not in ("Time", "Class")]
y, amt = te.Class.to_numpy(), te.Amount.to_numpy(); N, K = len(y), y.sum(); V = (amt * y).sum()
print(f"day 1: {len(tr):,} payments, {tr.Class.sum()} frauds | day 2: {N:,} payments, {K} frauds ({K/N:.3%}), {V:,.0f} euros of fraud")
def need(n, k):  # smallest random sample with a 95% chance of at least one of k cases among n
    lo, hi = 1, n
    while lo < hi:
        m = (lo + hi) // 2
        if hypergeom.pmf(0, n, k, m) <= .05: hi = m
        else: lo = m + 1
    return lo
print(f"no ranking: a random sample of {need(N, K):,} gives a 95% chance of finding one fraud")
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1]
rf = [RandomForestClassifier(200, random_state=s, n_jobs=5).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1] for s in range(5)]
for b in (100, 500):
    print(f"\nbudget {b}")
    for name, ps in {"forest": rf, "logistic": [lr], "forest x amount": [(p + 1e-4) * amt for p in rf], "amount only": [amt]}.items():
        r = []
        for p in ps:
            t = np.argsort(-p, kind="stable")[:b]; f = y[t].sum(); r.append([f, (amt * y)[t].sum() / V, (K - f) / (N - b), need(N - b, K - f)])
        r = np.array(r); m = r.mean(0)
        print(f"  {name:16s} finds {m[0]:.1f} frauds ({r[:,0].min():.0f} to {r[:,0].max():.0f}), {m[1]:.0%} of fraud value ({r[:,1].min():.0%} to {r[:,1].max():.0%}) | rate left {m[2]:.3%} | sample needed {m[3]:,.0f}")
