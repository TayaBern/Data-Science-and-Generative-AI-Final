# How much does leakage matter? Compare a mild leak (scaling) and a serious one (SMOTE before the split)
import numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
df = pd.read_csv("../materials/ds/loan_data.csv"); X, y = df.drop(columns="loan_status"), df.loan_status
print("LABEL MEANING: mean by loan_status")
print(df.groupby("loan_status")[["credit_score","defaults_on_file","debt_to_income_ratio","annual_income","age","interest_rate"]].mean().round(3).to_string())
print("share with status 1 when a default is on file:", round(df[df.defaults_on_file == 1].loan_status.mean(), 4))
print("\nMILD LEAK: scaler fitted before vs after the split, loan data")
for leak in (True, False):
    if leak:
        a, b, ya, yb = train_test_split(MinMaxScaler().fit_transform(X), y, test_size=.2, random_state=4567, stratify=y)
    else:
        a, b, ya, yb = train_test_split(X, y, test_size=.2, random_state=4567, stratify=y)
        s = MinMaxScaler().fit(a); a, b = s.transform(a), s.transform(b)
    print("leaky" if leak else "clean", round(accuracy_score(yb, LogisticRegression(max_iter=2000).fit(a, ya).predict(b)), 4))
print("\nSERIOUS LEAK: SMOTE before vs after the split, 1% rare class")
X, y = make_classification(n_samples=10000, n_features=10, n_informative=5, n_redundant=0, weights=[.99, .01], random_state=42)
for leak in (True, False):
    f, r = [], []
    for seed in (1, 2, 3):
        if leak:
            XX, yy = SMOTE(random_state=seed).fit_resample(X, y)
            a, b, ya, yb = train_test_split(XX, yy, test_size=.3, random_state=seed, stratify=yy)
        else:
            a, b, ya, yb = train_test_split(X, y, test_size=.3, random_state=seed, stratify=y)
            a, ya = SMOTE(random_state=seed).fit_resample(a, ya)
        p = RandomForestClassifier(100, random_state=seed, n_jobs=4).fit(a, ya).predict(b)
        f.append(f1_score(yb, p, average="macro")); r.append(recall_score(yb, p))
    print("leaky" if leak else "clean", "macro F1", np.round(f, 3), "rare class recall", np.round(r, 3))
