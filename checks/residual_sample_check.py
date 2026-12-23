# If an auditor tests the forest's top 100 and then a random sample of the other 2,900 records,
# how often does that sample contain none of the 32 rare cases left behind? (exact hypergeometric)
from scipy.stats import hypergeom
for n in (25, 60, 100, 200):
    print(f"random sample of {n}: chance of finding none of the 32 = {hypergeom.pmf(0, 2900, 32, n):.3f}, expected found = {n*32/2900:.2f}")
