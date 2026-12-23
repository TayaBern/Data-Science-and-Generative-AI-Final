# Discovery sampling: records needed for a 95% chance of finding at least one rare case, with and without ranking first.
# Uses the average number left after ranking from sample_and_value_check.py.
from scipy.stats import hypergeom
def need(N, k): return next(n for n in range(1, N + 1) if hypergeom.pmf(0, N, k, n) <= .05)
for name, k, found in (("as generated", 45, 17.6), ("random labels off", 30, 18.9)):
    left = round(k - found); a, b = need(3000, k), need(2900, left)
    print(f"{name}: no ranking {a} of 3,000 | after the top 100 are removed, about {left} left, {b} of 2,900 ({b/a:.1f} times as many)")
