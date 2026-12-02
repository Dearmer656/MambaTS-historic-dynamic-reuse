"""PAT-347: moving-block bootstrap over consecutive test origins (overlapping windows -> correlated errors).
rel(a, b): relative difference mean(a)/mean(b) - 1 with a 95% CI; blocks of length L (default = H) resampled with replacement."""
import numpy as np


def rel(a, b, L, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(a)
    nb = int(np.ceil(N / L))
    st = rng.integers(0, N - L + 1, (n, nb))
    idx = (st[:, :, None] + np.arange(L)).reshape(n, -1)[:, :N]
    d = a[idx].mean(1) / b[idx].mean(1) - 1
    lo, hi = np.percentile(d, [2.5, 97.5])
    return a.mean() / b.mean() - 1, lo, hi


def fmt(t):
    m, lo, hi = t
    return f'{100 * m:+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}]'
