# 1. How large must the follow-up sample be?  2. Does ranking by risk alone find the money?
# Amounts are INVENTED (lognormal, unrelated to risk), so part 2 shows a mechanism, not a real ledger.
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import hypergeom
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
base = dict(n_samples=10000, n_features=10, n_informative=5, n_redundant=0, weights=[.99, .01], random_state=42)
need = lambda k: next((n for n in range(1, 2901) if hypergeom.pmf(0, 2900, k, n) <= .05), 2900)
def one(X, y, s):
    a, b, ya, yb = train_test_split(X, y, test_size=.3, random_state=s, stratify=y)
    p = RandomForestClassifier(200, random_state=s).fit(a, ya).predict_proba(b)[:, 1]
    amt = np.random.default_rng(s).lognormal(7, 1.5, len(yb)); val = (amt * yb).sum(); r = []
    for score in (p, (p + 1e-4) * amt, amt):
        top = np.argsort(-score, kind="stable")[:100]; r += [yb[top].sum(), (amt * yb)[top].sum() / val]
    return r + [need(int(yb.sum() - r[0]))]
for name, kw in {"as generated": {}, "random labels off": {"flip_y": 0}}.items():
    X, y = make_classification(**base, **kw); r = np.array(Parallel(n_jobs=5)(delayed(one)(X, y, s) for s in range(20)))
    print(f"\n{name}: sample needed for a 95% chance of finding at least one missed case: median {np.median(r[:,6]):.0f} (range {r[:,6].min():.0f} to {r[:,6].max():.0f}) of 2,900")
    for i, k in enumerate(("risk only", "risk x amount", "amount only")): print(f"  top 100 by {k:14s} finds {r[:,2*i].mean():.1f} errors, {r[:,2*i+1].mean():.0%} of error value (range {r[:,2*i+1].min():.0%} to {r[:,2*i+1].max():.0%})")
