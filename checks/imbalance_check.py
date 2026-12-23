# Notebook 6.03 re-run: 1% rare class, read as an audit exception-testing problem
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, average_precision_score
X, y = make_classification(n_samples=10000, n_features=10, n_informative=5, n_redundant=0,
                           n_classes=2, weights=[0.99, 0.01], random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("test counts", np.bincount(yte))
def show(name, pred, score=None):
    print(f"{name:34s} acc={accuracy_score(yte,pred):.3f} prec1={precision_score(yte,pred,zero_division=0):.3f} "
          f"rec1={recall_score(yte,pred):.3f} macroF1={f1_score(yte,pred,average='macro'):.3f} flagged={int(pred.sum())}"
          + (f" AP={average_precision_score(yte,score):.3f}" if score is not None else ""))
show("always predict normal", np.zeros_like(yte))
models = {"logistic": LogisticRegression(random_state=42, max_iter=1000),
          "logistic balanced": LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced"),
          "random forest": RandomForestClassifier(200, random_state=42, n_jobs=2),
          "GBDT": GradientBoostingClassifier(random_state=42)}
for n, m in models.items():
    s = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    show(n, (s >= .5).astype(int), s)
    top = np.argsort(-s)[:100]
    print(f"{'':34s} review top 100 by score: finds {int(yte[top].sum())} of {int(yte.sum())}")
rng = np.random.default_rng(42)
r = [yte[rng.choice(len(yte), 100, replace=False)].sum() for _ in range(2000)]
print("random sample of 100 finds on average", round(float(np.mean(r)), 2))
