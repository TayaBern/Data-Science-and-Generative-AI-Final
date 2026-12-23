# How many disputed payments must be opened before the comparison in disagreement_check.py is reliable by value?
# Three ways of picking them: at random; the largest half first, then random; and in proportion to amount (monetary unit sampling, with replacement).
# Sizes and methods fixed before running. Model scores are cached in a file so reruns take seconds.
# Usage: python disagreement_size_check.py creditcard.csv scores.npz
import os, sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]).drop_duplicates()
tr, te = d[d.Time < 86400], d[d.Time >= 86400]
cols = [c for c in d if c not in ("Time", "Class")]
y, amt = te.Class.to_numpy(), te.Amount.to_numpy(); val = amt * y
if not os.path.exists(sys.argv[2]):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1]
    rf = [RandomForestClassifier(200, random_state=s, n_jobs=5).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1] for s in range(5)]
    np.savez(sys.argv[2], lr=lr, rf=np.array(rf))
z = np.load(sys.argv[2]); lr, rf = z["lr"], z["rf"]
rng = np.random.default_rng(1); R = 4000
top = lambda p, b: set(np.argsort(-p, kind="stable")[:b])
def pick(m, n):  # R random samples of n positions out of m, without replacement
    return np.argpartition(rng.random((R, m)), n - 1, 1)[:, :n] if n < m else np.tile(np.arange(m), (R, 1))
def est(side, n, how):
    n = min(n, len(side)); v, a = val[side], amt[side]
    if how == "random": return v[pick(len(side), n)].mean(1) * len(side)
    if how == "largest first":
        o = np.argsort(-a, kind="stable"); k = n // 2; rest = o[k:]
        return v[o[:k]].sum() + v[rest][pick(len(rest), n - k)].mean(1) * len(rest)
    i = rng.choice(len(side), (R, n), p=a / a.sum()); return y[side][i].mean(1) * a.sum()  # by amount
sizes = (20, 50, 100, 200)
for b in (100, 500):
    for name, other in {"forest v logistic": lambda p: lr, "forest v largest amount": lambda p: amt, "forest v risk x amount": lambda p: (p + 1e-4) * amt}.items():
        print(f"\neach rule chooses {b}, {name}: share of samples naming the better rule by value")
        sides = [(np.array(sorted(top(p, b) - top(other(p), b))), np.array(sorted(top(other(p), b) - top(p, b)))) for p in rf]
        for how in ("random", "largest first", "by amount"):
            out = [np.mean([np.mean(np.sign(est(A, n, how) - est(B, n, how)) == np.sign(val[A].sum() - val[B].sum())) for A, B in sides]) for n in sizes]
            print(f"  {how:14s}", "  ".join(f"{n} a side: {x:.0%}" for n, x in zip(sizes, out)))
        if b == 500 and "risk" in name:
            A, B = sides[0]; f = B[y[B] == 1]; r = np.argsort(np.argsort(-amt[B])) + 1
            print("  seed 0, risk x amount only:", len(B), "payments,", f"{amt[B].sum():,.0f} euros; its frauds are {amt[f].round(0).tolist()} euros, ranked by size", sorted(r[y[B] == 1].tolist()))
