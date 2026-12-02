"""PAT-347: does the direction-1 gain over FreshCast r follow the channel's slow (period > 1.1 day) power share?
Criterion fixed before the per-channel errors were computed (2026-12-02):
  per channel c (test): gain_c = 1 - MSE(r_full_rope)_c / MSE(r)_c.
  H holds on Traffic iff Spearman(slow_c, gain_c) > 0 with the 95% bootstrap CI over channels (2000 resamples) above 0.
  Secondary (reported, no pass/fail): same with D-vs-X gain 1 - MSE(r_full_rope)/MSE(rx_full_rope), other tags, other datasets
  (Weather 21 / ETTm1 7 channels: too few for a CI to mean much), and Traffic decile table.
usage: python pat347/perch_analyze.py"""
import numpy as np
from scipy.stats import spearmanr

fft = np.load('pat347/top1/shock/fft_shares.npz')
rng = np.random.default_rng(0)


def boot_rho(a, b, n=2000):
    r = [spearmanr(a[i], b[i])[0] for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return np.percentile(r, [2.5, 97.5])


for ds, key in (('traffic', 'Traffic'), ('weather', 'Weather'), ('ETTm1', 'ETTm1')):
    z = np.load(f'pat347/top1/perch/{ds}.npz')
    slow, daily = fft[f'{key}_slow'], fft[f'{key}_daily']
    r = z['mse_r'].mean(0)
    print(f'== {ds} (C {len(slow)}), mean test MSE r {z["mse_r"].mean():.5f}')
    for tag in ('r_full_rope', 'r_full_path', 'r_full_lie', 'r_vonly_rope', 'rx_full_rope'):
        g = 1 - z[f'mse_{tag}'].mean(0) / r
        rho = spearmanr(slow, g)[0]
        ci = boot_rho(slow, g) if len(slow) > 50 else (np.nan, np.nan)
        rd = spearmanr(daily, g)[0]
        print(f'  {tag:13s} gain vs r: mean over channels {g.mean():+.4f} | rho(slow, gain) {rho:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | '
              f'rho(daily, gain) {rd:+.3f}')
    gdx = 1 - z['mse_r_full_rope'].mean(0) / z['mse_rx_full_rope'].mean(0)
    ci = boot_rho(slow, gdx) if len(slow) > 50 else (np.nan, np.nan)
    print(f'  D vs X (rope): mean {gdx.mean():+.4f} | rho(slow, gain) {spearmanr(slow, gdx)[0]:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    if ds == 'traffic':
        g = 1 - z['mse_r_full_rope'].mean(0) / r
        q = np.quantile(slow, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, slow, side='right') - 1, 0, 9)
        print('  slow-share decile | slow range | n | gain vs r (rope, pooled MSE) | D vs X')
        for k in range(10):
            m = b == k
            gp = 1 - z['mse_r_full_rope'][:, m].mean() / z['mse_r'][:, m].mean()
            dx = 1 - z['mse_r_full_rope'][:, m].mean() / z['mse_rx_full_rope'][:, m].mean()
            print(f'  {k + 1:2d} | {slow[m].min():.3f}-{slow[m].max():.3f} | {m.sum():3d} | {gp:+.4f} | {dx:+.4f}')
        g = 1 - z['mse_r_full_rope'].mean(0) / r
        rho = spearmanr(slow, g)[0]; ci = boot_rho(slow, g)
        print(f'CRITERION (Traffic, r_full_rope): rho {rho:+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}] -> {"PASS" if ci[0] > 0 else "FAIL"}')
