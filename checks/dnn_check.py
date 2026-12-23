# Exercise 1 and 2 of notebook 6.02: does more training help, and against what baseline?
import time, numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error as mse
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(2)
d = load_diabetes()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.2, random_state=42)
print("train/test", Xtr.shape, Xte.shape)
print("predict the training mean, test MSE:", round(mse(yte, np.full(len(yte), ytr.mean())), 1))
print("linear regression, test MSE:", round(mse(yte, LinearRegression().fit(Xtr, ytr).predict(Xte)), 1))
def run(epochs, seed, width=5):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(10, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    dl = DataLoader(TensorDataset(T(Xtr), T(ytr).reshape(-1, 1)), batch_size=50, shuffle=True)
    opt = torch.optim.Adam(m.parameters(), lr=0.001); lossf = nn.MSELoss()
    for _ in range(epochs):
        for a, b in dl:
            opt.zero_grad(); lossf(m(a), b).backward(); opt.step()
    with torch.no_grad():
        return (mse(ytr, m(T(Xtr)).numpy().ravel()), mse(yte, m(T(Xte)).numpy().ravel()),
                sum(p.numel() for p in m.parameters()))
t = time.time()
for epochs, width in [(100, 5), (1000, 5), (1000, 64)]:
    r = [run(epochs, s, width) for s in (1, 2, 3)]
    print(f"epochs={epochs} width={width} params={r[0][2]} train MSE={[round(x[0]) for x in r]} test MSE={[round(x[1]) for x in r]}")
print("seconds", round(time.time() - t, 1))
