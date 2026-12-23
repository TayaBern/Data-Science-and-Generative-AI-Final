# Does a small transformer read contract clauses better than cheaper methods, and does that survive new sentence structure?
# Label 1 = the CLIENT carries unlimited liability. Both parties appear in every clause, so word counts alone cannot tell.
# Every word of the passive test is in the training data, in clauses that are risky as often as the rest ("losses
# indemnified ... shall be borne by the client"), so a failure comes from the new structure and not from unknown words
# (the flaw in version 1) or from words seen only in harmless clauses (the flaw in version 2).
# Invented clauses, tiny model trained from scratch: it shows how a method behaves, not how commercial tools perform.
import random, sys, numpy as np, torch, torch.nn as nn
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
FILL = ["", "subject to clause {n} ,", "during the term ,", "at its own cost ,", "following written notice ,", "in each contract year ,"]
VERB = {"indemnify": "indemnified", "compensate": "compensated", "reimburse": "reimbursed"}
LOSS = ["for all losses", "for any claim", "for third party damages"]; CAP = ["without limit", "up to the annual fee"]
def clause(r, style):
    a, b = r.sample(["client", "supplier"], 2); v, l, c = r.choice(list(VERB)), r.choice(LOSS), r.choice(CAP)
    f, g = (r.choice(FILL).format(n=r.randint(1, 20)) for _ in range(2)); y = int(a == "client" and c == "without limit")
    if style == "active": s = f"{f} the {a} shall , {g} {v} the {b} {l} {c}"
    elif style == "duty": s = f"{f} it is the duty of the {a} , {g} to {v} the {b} {l} {c}"
    elif style == "borne": s = f"{f} losses {VERB[v]} {l} shall , {g} be borne by the {a} {c}"
    else: s = f"{f} the {b} shall , {g} be {VERB[v]} by the {a} {l} {c}"          # passive
    return " ".join(s.split()), y
def data(seed, n, styles):
    r = random.Random(seed); X, y = zip(*[clause(r, r.choice(styles)) for _ in range(n)]); return X, np.array(y)
class Net(nn.Module):
    def __init__(s, V, d=48, L=40):
        super().__init__(); s.e = nn.Embedding(V, d, padding_idx=0); s.p = nn.Parameter(torch.randn(L, d) * .02)
        s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, .1, batch_first=True), 2, enable_nested_tensor=False); s.o = nn.Linear(d, 1)
    def forward(s, x):
        m = x == 0; h = s.t(s.e(x) + s.p[:x.shape[1]], src_key_padding_mask=m)
        return s.o((h * (~m)[..., None]).sum(1) / (~m).sum(1, keepdim=True)).squeeze(-1)
def run(seed, extra):
    torch.set_num_threads(1); torch.manual_seed(seed); seen = ["active", "duty", "borne"]
    X, y = data(seed, 3000 - extra, seen)
    if extra: Xp, yp = data(seed + 3000, extra, ["passive"]); X, y = X + Xp, np.r_[y, yp]
    tests = {"familiar": data(seed + 1000, 1000, ["active", "duty", "borne"]), "passive": data(seed + 2000, 1000, ["passive"])}
    vocab = {w: i + 2 for i, w in enumerate(sorted({w for t in X for w in t.split()}))}
    unknown = len({w for t in tests["passive"][0] for w in t.split()} - set(vocab))
    enc = lambda T: torch.tensor([([vocab.get(w, 1) for w in t.split()] + [0] * 40)[:40] for t in T])
    net = Net(len(vocab) + 2); opt = torch.optim.AdamW(net.parameters(), 2e-3); A, Y = enc(X), torch.tensor(y).float()
    for _ in range(12):
        net.train()
        for i in torch.randperm(len(A)).split(64):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(A[i]), Y[i]).backward(); opt.step()
    net.eval(); base = {k: make_pipeline(CountVectorizer(ngram_range=(1, n)), LogisticRegression(max_iter=2000)).fit(X, y) for k, n in (("word counts", 1), ("word pairs", 2))}
    out = {}
    for name, (T, z) in tests.items():
        with torch.no_grad(): P = {"transformer": torch.sigmoid(net(enc(T))).numpy()}
        P.update({k: m.predict_proba(T)[:, 1] for k, m in base.items()})
        for k, p in P.items(): out[name, k] = [((p > .5) == z).mean(), (p[z == 1] < .5).mean(), (p[z == 1] < .1).mean(), (p[z == 0] > .5).mean(), unknown]
    return out
extra = int(sys.argv[1]) if len(sys.argv) > 1 else 0
R = Parallel(n_jobs=4)(delayed(run)(s, extra) for s in range(8))
print(f"{extra} passive clauses among 3,000 for training (8 seeds)")
for k in R[0]:
    a = np.array([r[k] for r in R]); print(f"  {k[0]:9s}{k[1]:12s} accuracy {a[:,0].mean():.3f} | risky missed {a[:,1].mean():.1%} (seeds {a[:,1].min():.0%} to {a[:,1].max():.0%}) | missed with score under 0.1 {a[:,2].mean():.1%} | safe wrongly flagged {a[:,3].mean():.1%} | unknown words {a[:,4].max():.0f}")
