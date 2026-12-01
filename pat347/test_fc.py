"""PAT-347 checks of pat347/fc_official.py (python -m pat347.test_fc, GPU).
1. RKR has 5,006 parameters (paper).  2. 216 candidates; seasonal = value readout of X[t - jP + (h mod P)], ages <= K.
3. shape analogs: admissible (s + H <= t), recent ones inside K days, top-200 by cosine == brute force over the pool;
   readout == mu_q + sd_q / sd_c (y+ - mu_c).  4. causal: changing X[t:] leaves r unchanged.  5. descriptors (11) spot values.
6. untrained rule == brute-force numpy median / top-k mean / lam mix."""
import numpy as np
import torch

from pat347 import fc_official as fc

dev = 'cuda'
m = fc.RKR()
n = sum(p.numel() for p in m.parameters()); print('1 params', n); assert n == 5006
S = fc.Series('ETTh1', './dataset', dev)
H = 192
t = torch.tensor([9000, 12000, 13000], device=dev); c = torch.tensor([0, 3, 6], device=dev)
sp = fc.build(S, t, c, H)
R = fc.readout(S, t, c, sp['s'], sp['p'], H)
assert sp['s'].shape[1] == 216 and sp['z'].shape[-1] == 11
X = S.X.double().cpu().numpy()
for b in range(3):
    tt, cc = int(t[b]), int(c[b])
    for i, (P, j) in enumerate([(P, j) for P in (24, 168) for j in range(1, 9)]):
        s = tt - j * P
        assert int(sp['s'][b, i]) == s
        ref = np.array([X[s + h % P, cc] for h in range(H)])
        assert np.abs(R[b, i].double().cpu().numpy() - ref).max() < 1e-5
    q = X[tt - 96:tt, cc]; qc = q - q.mean()
    ss = sp['s'][b, 16:].cpu().numpy()
    assert (ss + H <= tt).all()
    rec = [s for s in range(tt - S.K, tt - H + 1) if s >= 96]
    order = S.order.cpu().numpy(); dist = [s for s in order if 96 <= s < tt - S.K][:500]
    def cosv(s):
        w = X[s - 96:s, cc]; wc = w - w.mean()
        return wc @ qc / (np.linalg.norm(wc) * np.linalg.norm(qc))
    allc = sorted([(cosv(s), s) for s in rec + dist], key=lambda z: -z[0])[:200]
    got = sorted(ss.tolist()); want = sorted(s for _, s in allc)
    assert got == want, (len(set(got) ^ set(want)))
    for k in (0, 57, 199):
        s = int(ss[k]); w = X[s - 96:s, cc]
        ref = q.mean() + max(q.std(), .01) / max(w.std(), .01) * (X[s:s + H, cc] - w.mean())
        assert np.abs(R[b, 16 + k].double().cpu().numpy() - ref).max() < 1e-4
    z = sp['z'][b, 16].cpu().numpy(); s = int(ss[0]); d = tt - s; w = X[s - 96:s, cc]
    zref = [0, 1, cosv(s), np.log1p(d / 24), min(d % 24, 24 - d % 24) / 12, min(d % 168, 168 - d % 168) / 84,
            abs(w.mean() - q.mean()) / max(q.std(), .01), np.log(max(w.std(), .01) / max(q.std(), .01))]
    assert np.abs(z[:8] - np.array(zref)).max() < 1e-3, (z[:8], zref)
print('2/3/5 candidates, readouts, top-200, descriptors OK')
torch.manual_seed(0); m = fc.RKR().to(dev)
r0 = fc.memory_forecast(S, m, t, c, H)
X2 = S.X.clone(); S.X[13000:] = 7.0; S.ws = fc.win_stats(S.X)
r1 = fc.memory_forecast(S, m, t, c, H)
print('4 causal max|diff| (origins 9000/12000/13000 after changing X[13000:])', float((r0 - r1).abs().max()))
assert torch.allclose(r0, r1, atol=1e-6)
S.X = X2; S.ws = fc.win_stats(S.X)
ur = dict(lam=torch.tensor([0.25] * 7, device=dev), med=torch.tensor([5] * 7, device=dev), sh=torch.tensor([2] * 7, device=dev))
_, ru = fc.memory_forecast(S, m, t, c, H, ur)
Rn = R.double().cpu().numpy()
for b in range(3):
    med = np.median(Rn[b, 8:10], 0)                                              # med index 5 = weekly, M = 2
    sh = Rn[b, 16:16 + 50].mean(0)                                               # sh index 2 = k = 50
    assert np.abs(ru[b].double().cpu().numpy() - (0.25 * med + 0.75 * sh)).max() < 1e-4
print('6 untrained rule OK')
print('ALL OK')
