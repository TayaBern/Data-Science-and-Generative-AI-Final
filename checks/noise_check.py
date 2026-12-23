# How much of the rare-case result in notebook 6_03's data comes from randomly assigned labels?
# Same generator with its default 1% label noise and with the noise switched off, 20 random 70/30 splits.
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import hypergeom
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
base = dict(n_samples=10000, n_features=10, n_informative=5, n_redundant=0, weights=[.99, .01], random_state=42)
def one(X, y, s):
    a, b, ya, yb = train_test_split(X, y, test_size=.3, random_state=s, stratify=y)
    p = RandomForestClassifier(200, random_state=s).fit(a, ya).predict_proba(b)[:, 1]
    return int(yb[np.argsort(-p, kind="stable")[:100]].sum()), int(yb.sum())
for name, kw in {"with label noise": {}, "noise off": {"flip_y": 0}}.items():
    X, y = make_classification(**base, **kw)
    r = np.array(Parallel(n_jobs=5)(delayed(one)(X, y, s) for s in range(20)))
    n = int(r[0, 1]); left = n - r[:, 0]
    miss = [hypergeom.pmf(0, 2900, k, 60) for k in left]
    print(f"{name:17s} rare {n} of 3000 ({n/30:.2f}%) | top 100 finds mean {r[:,0].mean():.1f} (range {r[:,0].min()} to {r[:,0].max()}) "
          f"| left in 2900 mean {left.mean():.1f} ({left.mean()/29:.2f}%) | random 60 finds none: mean {np.mean(miss):.2f}")
