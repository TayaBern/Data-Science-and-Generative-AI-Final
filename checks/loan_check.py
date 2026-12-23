# Week 7 loan notebook: same split and models as the seminar, plus extra checks
import time, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
t = time.time()
df = pd.read_csv("../materials/ds/loan_data.csv")
print(df.shape, "missing", int(df.isna().sum().sum()), "duplicates", int(df.duplicated().sum()))
print(df.dtypes.to_string()); print(df.describe().T[["mean","min","max"]].round(2).to_string())
print("target share", df.loan_status.value_counts(normalize=True).round(4).to_dict())
X, y = df.drop(columns="loan_status"), df.loan_status
a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=4567, stratify=y)
M = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=4567)),
     "random forest": RandomForestClassifier(100, random_state=4567, n_jobs=4),
     "forest min leaf 20": RandomForestClassifier(100, min_samples_leaf=20, random_state=4567, n_jobs=4),
     "GBDT": GradientBoostingClassifier(n_estimators=80, random_state=4567)}
print("majority class test accuracy", round(yb.value_counts(normalize=True).max(), 3))
for n, m in M.items():
    m.fit(a, ya); p = m.predict(b)
    print(f"{n:20s} train acc={accuracy_score(ya,m.predict(a)):.3f} test acc={accuracy_score(yb,p):.3f} "
          f"macroF1={f1_score(yb,p,average='macro'):.3f} AUC={roc_auc_score(yb,m.predict_proba(b)[:,1]):.3f} cm={confusion_matrix(yb,p).tolist()}")
g = M["GBDT"]; s = b.sample(3000, random_state=1)
imp = permutation_importance(g, s, yb.loc[s.index], n_repeats=5, random_state=1, n_jobs=2)
print("permutation importance", pd.Series(imp.importances_mean, X.columns).sort_values(ascending=False).head(8).round(4).to_dict())
if "age" in X:
    for lo, hi in [(0, 25), (25, 35), (35, 50), (50, 200)]:
        k = (b.age >= lo) & (b.age < hi)
        if k.sum(): print(f"age {lo}-{hi}: n={k.sum()} actual 1 rate={yb[k].mean():.3f} predicted 1 rate={g.predict(b[k]).mean():.3f} acc={accuracy_score(yb[k], g.predict(b[k])):.3f}")
print("seconds", round(time.time() - t, 1))
