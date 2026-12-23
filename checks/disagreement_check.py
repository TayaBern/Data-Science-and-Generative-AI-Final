# Can a team compare two ways of choosing items by opening only the ones they disagree about?
# If rules A and B each choose b items, items on both lists and on neither add nothing to the difference between them.
# So the difference in fraud value found = value in (A only) minus value in (B only), at most 2b items to open.
# Data and models as in real_fraud_check.py. Design fixed before running: budgets 100 and 500, five seeds, 20,000 draws.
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
y, amt = te.Class.to_numpy(), te.Amount.to_numpy(); N, K = len(y), int(y.sum()); val = amt * y; V = val.sum()
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1]
rf = [RandomForestClassifier(200, random_state=s, n_jobs=5).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1] for s in range(5)]
rng = np.random.default_rng(0)
top = lambda p, b: set(np.argsort(-p, kind="stable")[:b])
print(f"{N:,} payments, {K} frauds, {V:,.0f} euros of fraud")
for b in (100, 500):
    print(f"\neach rule chooses {b}")
    for name, other in {"forest v logistic": lambda p: lr, "forest v largest amount": lambda p: amt, "forest v forest x amount": lambda p: (p + 1e-4) * amt}.items():
        r = []
        for p in rf:
            A, B = top(p, b), top(other(p), b); a, c = np.array(sorted(A - B)), np.array(sorted(B - A)); both = A & B
            dv, dn = val[a].sum() - val[c].sum(), y[a].sum() - y[c].sum()
            row = [len(both), len(a), y[a].sum(), y[c].sum(), val[a].sum() / V, val[c].sum() / V, y[list(A | B)].sum(), val[list(A | B)].sum() / V]
            for n in (20, 50):
                n = min(n, len(a))
                ia = np.argsort(rng.random((20000, len(a))), 1)[:, :n]; ic = np.argsort(rng.random((20000, len(c))), 1)[:, :n]
                ev = val[a][ia].mean(1) * len(a) - val[c][ic].mean(1) * len(c); en = y[a][ia].mean(1) * len(a) - y[c][ic].mean(1) * len(c)
                row += [np.mean(np.sign(ev) == np.sign(dv)), np.mean(np.sign(en) == np.sign(dn))]
            r.append(row)
        # Added after the first run failed for the last pair at 500: open the k largest payments on each side for certain,
        # then a random (20 - k) of the others, scaled up. Same 40 payments opened. k = 10 was fixed before running.
        lf = []
        for p in rf:
            A, B = top(p, b), top(other(p), b); est = 0
            for side, sign in ((np.array(sorted(A - B)), 1), (np.array(sorted(B - A)), -1)):
                o = side[np.argsort(-amt[side], kind="stable")]; big, rest = o[:10], o[10:]
                i = np.argsort(rng.random((20000, len(rest))), 1)[:, :10]
                est = est + sign * (val[big].sum() + val[rest][i].mean(1) * len(rest))
            lf.append(np.mean(np.sign(est) == np.sign(val[list(A - B)].sum() - val[list(B - A)].sum())))
        print(f"  {name}: 10 largest plus 10 random from each side names the better rule by value {np.mean(lf):.0%} of the time (seeds {min(lf):.0%} to {max(lf):.0%})")
        r = np.array(r, float); m = r.mean(0)
        print(f"  {name}: on both lists {m[0]:.1f}, on one list only {m[1]:.1f} each")
        print(f"     first rule only: {m[2]:.1f} frauds, {m[4]:.0%} of value | second rule only: {m[3]:.1f} frauds, {m[5]:.0%} of value | both rules together: {m[6]:.1f} frauds, {m[7]:.0%} of value")
        print(f"     opening a random 20 from each side names the better rule by value {m[8]:.0%} of the time, by number {m[9]:.0%} | random 50: {m[10]:.0%} and {m[11]:.0%}")
print("\nchance that a random second sample from what is left finds no fraud (forest seed average)")
for nm, f in {"largest amount": lambda p: amt, "logistic": lambda p: lr, "forest": lambda p: p, "forest x amount": lambda p: (p + 1e-4) * amt}.items():
    out = [[hypergeom.pmf(0, N - 100, K - int(y[list(top(f(p), 100))].sum()), n) for n in (60, 100, 200, 500)] for p in rf]
    print(f"  first 100 by {nm:16s}", " ".join(f"{n}: {x:.0%}" for n, x in zip((60, 100, 200, 500), np.mean(out, 0))))
