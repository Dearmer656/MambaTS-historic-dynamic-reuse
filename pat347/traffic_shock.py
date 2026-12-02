"""PAT-347 use-case search: Traffic sensors with many shock/impulse-response events (not stationary).
Baseline (causal) = median of the same hour in the previous 4 weeks.  z = (x - baseline) / (1.4826 * MAD of x - baseline, per sensor).
Flat (imputed) stretches are excluded (z = 0).  Event = run of hours with |z| > ZT.
Network-wide hours (> NET_FRAC of sensors with |z| > ZT, e.g. holidays) are counted separately from local events.
Figures: fig1 = picked sensors, day x hour heatmaps (raw occupancy | z); fig2 = all sensors x days, daily max |z|.
usage: python -m pat347.traffic_shock OUT_DIR"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ZT, NET_Z, MIN_LEN = 6.0, 1.5, 2

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
df = pd.read_csv('dataset/traffic/traffic.csv')
dates = pd.to_datetime(df['date'])
X = df.drop(columns='date').values.astype(np.float64)                 # T x 862, hourly occupancy
T, C = X.shape
n_tr, n_te = int(T * 0.7), int(T * 0.2)
b_val, b_te = n_tr, T - n_te
how = ((dates.dt.dayofweek * 24 + dates.dt.hour).values)
lag = np.stack([np.r_[np.full((168 * k, C), np.nan), X[:-168 * k]] for k in range(1, 5)])   # same hour, previous 1..4 weeks
base = np.nanmedian(lag, 0)                                            # causal baseline (robust to level shifts after ~2 weeks)
res = X - base
hod = dates.dt.hour.values
sc = np.stack([np.nanmedian(np.abs(res[hod == h]), 0) * 1.4826 for h in range(24)])   # robust scale per (hour of day, sensor)
z = res / np.maximum(sc[hod], 1e-3)
roll = pd.DataFrame(X).rolling(24, min_periods=1).std().values
flat = (roll < 1e-6) | np.isnan(base)                                  # flat (imputed) stretches and the first 4 weeks: excluded
flat = flat | np.r_[flat[24:], np.ones((24, C), bool)]                 # also the day before a flat stretch ends
z[flat] = 0.0
print(f'flat/excluded cells {flat.mean():.1%}')
hit = np.abs(z) > ZT
net = np.abs(np.median(z, 1)) > NET_Z                                  # network-wide hours (holidays etc.): the median sensor deviates
loc = hit & ~net[:, None]


def events(col):
    """local events = runs of >= MIN_LEN consecutive local-hit hours."""
    d = np.diff(np.r_[0, col.astype(int), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a, b) for a, b in zip(s, e) if b - a >= MIN_LEN]


ev = [events(loc[:, c]) for c in range(C)]
n_ev = np.array([len(e) for e in ev])
n_ev_te = np.array([sum(a >= b_te for a, _ in e) for e in ev])
order = np.argsort(-n_ev)
print(f'T {T} C {C} | network-wide hours {net.sum()} ({net.mean():.1%}) | local events per sensor: median {np.median(n_ev):.0f}, '
      f'p90 {np.percentile(n_ev, 90):.0f}, max {n_ev.max()} | sensors with >=1 test event {np.mean(n_ev_te > 0):.1%}')
print('top sensors (events all / test):', [(int(c), int(n_ev[c]), int(n_ev_te[c])) for c in order[:10]])
pick = [int(c) for c in order[:4]] + [int(np.argsort(n_ev)[C // 10])]
np.savez(f'{out}/traffic_shock.npz', n_ev=n_ev, n_ev_te=n_ev_te, net=net, pick=pick)

D = T // 24
day0 = dates.iloc[0].normalize()
fig, ax = plt.subplots(2, len(pick), figsize=(3.3 * len(pick), 11), sharey=True)
for k, c in enumerate(pick):
    raw = X[:D * 24, c].reshape(D, 24)
    zz = z[:D * 24, c].reshape(D, 24)
    im0 = ax[0, k].imshow(raw, aspect='auto', cmap='viridis', interpolation='nearest', vmax=np.percentile(raw, 99.5))
    im1 = ax[1, k].imshow(np.clip(zz, -10, 10), aspect='auto', cmap='RdBu_r', vmin=-10, vmax=10, interpolation='nearest')
    tag = 'calm (p10)' if k == len(pick) - 1 else f'top-{k + 1} shock'
    ax[0, k].set_title(f'sensor {c} — {tag}\nlocal events {n_ev[c]} (test {n_ev_te[c]})', fontsize=10)
    ax[1, k].set_title(f'sensor {c}: z vs hour-of-week median', fontsize=10)
    for a in ax[:, k]:
        for b, lab in ((b_val, 'val'), (b_te, 'test')):
            a.axhline(b / 24, color='k', lw=0.8, ls='--')
            a.text(23.4, b / 24 - 3, lab, ha='right', fontsize=8, color='k')
        a.set_xticks([0, 6, 12, 18, 23])
        a.set_xlabel('hour of day')
    fig.colorbar(im0, ax=ax[0, k], fraction=0.05, label='occupancy')
    fig.colorbar(im1, ax=ax[1, k], fraction=0.05, label='z (clipped ±10)')
yt = np.arange(0, D, 60)
for a in ax[:, 0]:
    a.set_yticks(yt); a.set_yticklabels([(day0 + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d') for d in yt], fontsize=8)
fig.suptitle(f'Traffic: day x hour heatmaps. Top: raw occupancy. Bottom: z = (x - median of same hour, previous 4 weeks) / (hour, sensor) MAD; flat stretches blanked. '
             f'Local event = >= {MIN_LEN} h with |z| > {ZT:g}, excluding network-wide hours', fontsize=11)
fig.tight_layout()
fig.savefig(f'{out}/fig1_sensors.png', dpi=110)

dz = np.abs(z[:D * 24]).reshape(D, 24, C).max(1).T                     # C x D
dz = dz[order]
fig, ax = plt.subplots(1, 1, figsize=(16, 7))
im = ax.imshow(np.clip(dz, 0, 15), aspect='auto', cmap='magma', interpolation='nearest')
for b in (b_val, b_te):
    ax.axvline(b / 24, color='c', lw=1, ls='--')
xt = np.arange(0, D, 30)
ax.set_xticks(xt); ax.set_xticklabels([(day0 + pd.Timedelta(days=int(d))).strftime('%m-%d\n%Y') for d in xt], fontsize=7)
ax.set_ylabel('sensors, sorted by number of local events (most at top)')
ax.set_title('All 862 sensors x days: daily max |z| (clipped at 15). Vertical stripes = network-wide days (holidays); '
             'isolated dots = local shocks. Dashed: val / test start')
fig.colorbar(im, ax=ax, fraction=0.02, label='daily max |z|')
fig.tight_layout()
fig.savefig(f'{out}/fig2_network.png', dpi=110)

# fig3: zoom on the 3 biggest local events of the top sensor (2 weeks around each), hours x days
c = pick[0]
big = sorted(ev[c], key=lambda e: -np.abs(z[e[0]:e[1], c]).max())[:3]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
for a, (s, e) in zip(ax, big):
    d0 = max(0, s // 24 - 7)
    seg = X[d0 * 24:(d0 + 15) * 24, c].reshape(15, 24)
    bs = np.nan_to_num(base)[d0 * 24:(d0 + 15) * 24, c].reshape(15, 24)
    a.imshow(np.c_[seg, np.full((15, 1), np.nan), bs], aspect='auto', cmap='viridis', interpolation='nearest')
    a.axhline(s // 24 - d0, color='r', lw=1)
    a.set_yticks(range(15)); a.set_yticklabels([(day0 + pd.Timedelta(days=d0 + i)).strftime('%a %m-%d') for i in range(15)], fontsize=7)
    a.set_xticks([0, 12, 25, 37]); a.set_xticklabels(['0h', '12h', 'base 0h', '12h'])
    a.set_title(f'sensor {c}: event at {dates.iloc[s]:%Y-%m-%d %H}h, len {e - s} h, max|z| {np.abs(z[s:e, c]).max():.0f}', fontsize=9)
fig.suptitle('Zoom: 2 weeks around the 3 largest local events (left block = observed, right block = hour-of-week median baseline)')
fig.tight_layout()
fig.savefig(f'{out}/fig3_zoom.png', dpi=110)
print('saved', out)

# fig4: event-locked z (onset at k = 0): does a shock decay gradually (impulse response) or switch on/off?
K = np.arange(-6, 49)
segs = {'pos': [], 'neg': []}
for c in range(C):
    for s, e in ev[c]:
        if s + K[0] >= 0 and s + K[-1] < T and not net[s + K[0]:s + K[-1] + 1].any():
            seg = z[s + K, c]
            segs['pos' if z[s:e, c].mean() > 0 else 'neg'].append(seg * np.sign(seg[6]))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, (k, v) in zip(ax, segs.items()):
    v = np.array(v)
    lens = np.array([np.argmax(np.abs(r[6:]) <= ZT) for r in v])
    q = np.percentile(v, [25, 50, 75], 0)
    a.fill_between(K, q[0], q[2], alpha=0.3); a.plot(K, q[1], lw=2)
    a.axhline(ZT, ls='--', c='gray'); a.axvline(0, c='r', lw=0.8)
    a.set_title(f'{k} events (n={len(v)}), sign-aligned z, median & IQR; duration median {np.median(lens):.0f} h, p90 {np.percentile(lens, 90):.0f} h', fontsize=9)
    a.set_xlabel('hours from onset'); a.set_ylim(-5, 40)
    print(k, len(v), 'median z at k=0,1,2,3,6,12,24:', np.round(q[1][[6, 7, 8, 9, 12, 18, 30]], 1), 'dur median', np.median(lens), 'p90', np.percentile(lens, 90))
fig.suptitle('Event-locked response: local events, all sensors, excluding windows touching network-wide hours')
fig.tight_layout()
fig.savefig(f'{out}/fig4_event_locked.png', dpi=110)
