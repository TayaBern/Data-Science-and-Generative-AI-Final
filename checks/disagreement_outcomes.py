# Splits the disagreement test into right, wrong and blank (no fraud found on either side). Random opening only.
# Usage: python disagreement_outcomes.py creditcard.csv scores.npz (scores from disagreement_size_check.py)
import sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1], usecols=None).drop_duplicates(); te = d[d.Time >= 86400]
y, amt = te.Class.to_numpy(), te.Amount.to_numpy(); val = amt * y
z = np.load(sys.argv[2]); lr, rf = z["lr"], z["rf"]; rng = np.random.default_rng(2); R = 20000
top = lambda p, b: set(np.argsort(-p, kind="stable")[:b])
def totals(side, n):  # scaled-up number and value of fraud from n random items; only frauds matter, so draw which frauds are hit
    f = side[y[side] == 1]; m = len(side); n = min(n, m)
    if len(f) == 0: return np.zeros(R), np.zeros(R)
    left, hit = np.full(R, n), np.zeros((R, len(f)), bool)  # sequential draws give exact sampling without replacement
    for j in range(len(f)):
        hit[:, j] = rng.random(R) < left / (m - j); left = left - hit[:, j]
    return hit.sum(1) * m / n, hit @ val[f] * m / n
for b in (100, 500):
    for name, other in {"forest v logistic": lambda p: lr, "forest v largest amount": lambda p: amt, "forest v risk x amount": lambda p: (p + 1e-4) * amt}.items():
        S = [(np.array(sorted(top(p, b) - top(other(p), b))), np.array(sorted(top(other(p), b) - top(p, b)))) for p in rf]
        for n in (20, 50, 200):
            o = []
            for A, B in S:
                a, c = totals(A, n), totals(B, n); r = []
                for k, w in ((1, val), (0, y)):
                    dif = np.sign(a[k] - c[k]); true = np.sign(w[A].sum() - w[B].sum()); r += [np.mean(dif == true), np.mean(dif == -true), np.mean(dif == 0)]
                o.append(r)
            m = np.mean(o, 0); print(f"lists {b}, {name}, {n} a side | value: right {m[0]:.1%} wrong {m[1]:.1%} blank {m[2]:.1%} | number: right {m[3]:.1%} wrong {m[4]:.1%} blank or tie {m[5]:.1%}")
