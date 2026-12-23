# Is the forest's lead over logistic regression on notebook 6_03's data luck? 20 random 70/30 splits.
import time, numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
t = time.time()
args = dict(n_samples=10000, n_features=10, n_informative=5, n_redundant=0, weights=[.99, .01], random_state=42)
X, y = make_classification(**args)
clean = make_classification(**args, flip_y=0)[1]
print("rare labels", int(y.sum()), "with label noise switched off", int(clean.sum()))
def one(s):
    a, b, ya, yb = train_test_split(X, y, test_size=.3, random_state=s, stratify=y)
    out = []
    for m in (RandomForestClassifier(200, random_state=s), LogisticRegression(max_iter=1000)):
        p = m.fit(a, ya).predict_proba(b)[:, 1]
        out.append(int(yb[np.argsort(-p, kind="stable")[:100]].sum()))
    return out + [int(yb.sum())]
r = np.array(Parallel(n_jobs=5)(delayed(one)(s) for s in range(20)))
print("rare cases per test set", set(r[:, 2].tolist()))
print("forest top 100: mean", r[:, 0].mean(), "range", r[:, 0].min(), r[:, 0].max())
print("logistic top 100: mean", r[:, 1].mean(), "range", r[:, 1].min(), r[:, 1].max())
print("splits where forest leads", int((r[:, 0] > r[:, 1]).sum()), "of 20; seconds", round(time.time() - t, 1))
