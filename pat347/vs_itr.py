"""PAT-347: paired bootstrap (test origins, 2000 resamples, seed 0) of direction-1 arms vs FreshCast r and vs iTransformer+FreshCast (H96, s3047).
usage: python pat347/vs_itr.py"""
import numpy as np

D = [('ETTm1', 'M1', 'pat347/top1/out'), ('weather', 'W', 'pat347/top1/out_weather'), ('traffic', 'T', 'pat347/top1/out_traffic'),
     ('ETTh2', 'E', 'pat347/top1/out_ETTh2'), ('ETTm2', 'M2', 'pat347/top1/out_ETTm2'), ('electricity', 'EL', 'pat347/top1/out_electricity')]
rng = np.random.default_rng(0)


def ci(a, b, n=2000):
    """relative difference mean(a)/mean(b) - 1 with paired bootstrap CI over origins."""
    i = rng.integers(0, len(a), (n, len(a)))
    d = a[i].mean(1) / b[i].mean(1) - 1
    return a.mean() / b.mean() - 1, *np.percentile(d, [2.5, 97.5])


for ds, code, out in D:
    t = np.load(f'pat347/top1/{ds}_top1.npz')['test_t']
    it = np.load(f'pat347/fc/eval_po/itr_{code}_H96_s3047_perorigin.npz')
    assert np.array_equal(t, it['t']), ds
    fc = it['fc']
    print(f'== {ds}: r {np.load(f"{out}/r_full_rope.npz")["r"].mean():.5f}  iTr+FC {fc.mean():.5f}')
    for tag in ('r_full_rope', 'r_full_path', 'r_full_lie', 'rx_full_rope', 'r_vonly_rope'):
        try:
            z = np.load(f'{out}/{tag}.npz')
        except FileNotFoundError:
            continue
        m, r = z['model'], z['r']
        a, b = ci(m, r), ci(m, fc)
        print(f'  {tag:13s} {m.mean():.5f} | vs r {100 * a[0]:+6.2f}% [{100 * a[1]:+6.2f}, {100 * a[2]:+6.2f}] | '
              f'vs iTr+FC {100 * b[0]:+6.2f}% [{100 * b[1]:+6.2f}, {100 * b[2]:+6.2f}]')
    d, x = np.load(f'{out}/r_full_rope.npz')['model'], np.load(f'{out}/rx_full_rope.npz')['model']
    c = ci(d, x)
    print(f'  D vs X (rope) {100 * c[0]:+6.2f}% [{100 * c[1]:+6.2f}, {100 * c[2]:+6.2f}]')
