# Figure: how big must the follow-up sample be as more top-ranked payments are tested first? Same data, split and model as real_fraud_check.py.
# Also a control: the same budget spent on randomly chosen payments.
import sys, numpy as np, pandas as pd
from scipy.stats import hypergeom
from sklearn.ensemble import RandomForestClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../materials/fraud/creditcard.csv").drop_duplicates()
tr, te = d[d.Time < 86400], d[d.Time >= 86400]; cols = [c for c in d if c not in ("Time", "Class")]
y = te.Class.to_numpy(); N, K = len(y), int(y.sum())
def need(n, k):
    lo, hi = 1, n
    while lo < hi:
        m = (lo + hi) // 2
        if hypergeom.pmf(0, n, k, m) <= .05: hi = m
        else: lo = m + 1
    return lo
B = [0, 25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000]
runs = []
for s in range(5):
    p = RandomForestClassifier(200, random_state=s, n_jobs=5).fit(tr[cols], tr.Class).predict_proba(te[cols])[:, 1]
    c = np.concatenate([[0], np.cumsum(y[np.argsort(-p, kind="stable")])]); runs.append([K - c[b] for b in B])
left = np.array(runs).mean(0); size = [need(N - b, int(round(k))) for b, k in zip(B, left)]
print("tested first | frauds left | random sample for 95% chance of finding one")
for b, k, n in zip(B, left, size): print(f"{b:12d} | {k:11.1f} | {n:,}")
plt.rcParams.update({"font.family": "Arial", "font.size": 9})
f, a = plt.subplots(figsize=(6.2, 2.9), dpi=300); a.plot(B, size, color="#2a78d6", lw=2, marker="o", ms=5, mec="white", mew=1)
for b in (0, 100, 500): a.annotate(f"{size[B.index(b)]:,}", (b, size[B.index(b)]), xytext=(6, -12), textcoords="offset points", color="#333333")
a.set_xlabel("Highest-risk payments tested first"); a.set_ylabel("Random sample needed"); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
a.set_ylim(0, max(size) * 1.12); a.set_xlim(-15, 1040); a.grid(axis="y", color="#e6e6e6", lw=.7); a.set_axisbelow(True)
for s in ("top", "right"): a.spines[s].set_visible(False)
f.tight_layout(); f.savefig("../outputs/real_fraud_curve.png")
