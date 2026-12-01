"""PAT-347 checks (run: python -m pat347.test_p347 from the worktree root, on a GPU node).
1. Retriever == brute-force numpy loops (seasonal medians, shape top-k with anchored readout, per-channel mix).
2. Causal audit: changing X[t:] leaves R(t) unchanged; changing X[t - MEM - 1] too; changing X[t - 1] changes it.
3. Lie: zero generator -> lie == nope; lie_scores == explicit products A_i ... A_{j+1} of the key variable (C = 3);
   C = 1 causal half == Panda lowrank_scores (PAT-336 reference); gradients reach the Lie projections.
4. PaTH refactor: path_scores == explicit Householder products (as pat317 check 3).
5. Residual model: zero head -> y_hat == R exactly; gradients reach r_embedding; R tokens never change lookback-token outputs
   (causal mask); direct forward unchanged by the residual flag.
6. Datasets: RetrDirect / RetrResidual origin sets equal, x/y alignment with the full series, t >= 2048, mask = split end.
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch

from layers.SelfAttention_Family import TimeAttention, lie_factors, lie_scores, path_scores
from pat347.freshcast import HMAX, KS, MEM, QL, SD_MIN, WS, Retriever

torch.manual_seed(0); np.random.seed(0)
dev = 'cuda'

# 1 brute force
T, C = 3000, 3
X = np.cumsum(np.random.randn(T, C), 0) * 0.1 + np.sin(np.arange(T) / 24 * 2 * np.pi)[:, None]
retr = Retriever(X, (24, 168), dev)
ts = [2048, 2500, 2231]
S, Sh = retr.variants(torch.tensor(ts, device=dev))
S, Sh = S.double().cpu().numpy(), Sh.double().cpu().numpy()
err = 0.
for b, t in enumerate(ts):
    for c in range(C):
        for vi, (P, M) in enumerate(retr.svars):
            for h in (0, 1, 23, 24, 167, 168, 500, 767):
                base = P * int(np.ceil((h + 1) / P))
                vals = [X[t + h - base - m * P, c] for m in range(M) if t + h - base - m * P >= t - MEM]
                err = max(err, abs(np.median(vals) - S[b, vi, c, h]))
        q = X[t - QL:t, c]; qc = q - q.mean()
        cands = []
        for s in range(t - MEM + QL, t - HMAX + 1):
            w = X[s - QL:s, c]; wc = w - w.mean()
            cands.append((wc @ qc / (np.linalg.norm(wc) * np.linalg.norm(qc)), s))
        cands.sort(key=lambda z: -z[0])
        sdq = max(q.std(), SD_MIN)
        for ki, k in enumerate(KS):
            r = np.mean([q.mean() + sdq * (X[s:s + HMAX, c] - X[s - QL:s, c].mean()) / max(X[s - QL:s, c].std(), SD_MIN) for _, s in cands[:k]], 0)
            err = max(err, np.abs(r - Sh[b, ki, c]).max())
print('1 retriever vs brute force max|diff|', err); assert err < 1e-3
si, ki, wi = np.array([0, 5, 7]), np.array([4, 0, 2]), np.array([1, 4, 0])
retr.set_params(si, ki, wi)
R = retr(torch.tensor(ts, device=dev)).cpu().numpy()
ref = np.stack([np.stack([WS[wi[c]] * S[b, si[c], c] + (1 - WS[wi[c]]) * Sh[b, ki[c], c] for c in range(C)], -1) for b in range(len(ts))])
print('1 mix max|diff|', np.abs(R - ref).max()); assert np.abs(R - ref).max() < 1e-3

# 2 causal audit
t = 2600
r0 = retr(torch.tensor([t], device=dev))
X2 = X.copy(); X2[t:] = 1e3 * np.random.randn(*X2[t:].shape); X2[t - MEM - 1] = 1e3
r2 = Retriever(X2, (24, 168), dev); r2.params = retr.params
d_future = float((r2(torch.tensor([t], device=dev)) - r0).abs().max())
X3 = X.copy(); X3[t - 1] += 5.
r3 = Retriever(X3, (24, 168), dev); r3.params = retr.params
d_past = float((r3(torch.tensor([t], device=dev)) - r0).abs().max())
print('2 causal: change X[t:], X[t-MEM-1] ->', d_future, '| change X[t-1] ->', d_past); assert d_future == 0 and d_past > 0

# 3 Lie
dt = torch.float64
B, Hh, E = 2, 2, 8
D = Hh * E
a = TimeAttention(True, attention_dropout=0.0, d_model=D, num_heads=Hh, pos='lie').to(dt).eval()
b_ = TimeAttention(True, attention_dropout=0.0, d_model=D, num_heads=Hh, pos='nope').to(dt).eval()
b_.attn_bias.load_state_dict(a.attn_bias.state_dict())
Cn, N = 3, 5
q, k, v = (torch.randn(B, Cn * N, Hh, E, dtype=dt) for _ in range(3))
x = torch.randn(B, Cn * N, D, dtype=dt)
torch.nn.init.zeros_(a.lie_gen_proj.weight); torch.nn.init.zeros_(a.lie_gen_proj.bias)
with torch.no_grad():
    a.lie_gen_proj.bias.view(Hh, -1)[:, -1] = -1e4                         # dt = 2 sigmoid -> 0 -> A = I
o1, o2 = a(q, k, v, None, Cn, N, x=x)[0], b_(q, k, v, None, Cn, N)[0]
print('3a lie(dt=0) vs nope', float((o1 - o2).abs().max())); assert (o1 - o2).abs().max() < 1e-12
r = 4
qq, kk = torch.randn(1, 1, Cn * N, E, dtype=dt), torch.randn(1, 1, Cn * N, E, dtype=dt)
basis = torch.randn(1, 1, Cn * N, r, E, dtype=dt); gen = torch.randn(1, 1, Cn * N, r * (r - 1) // 2 + r + 1, dtype=dt)
Q, G = lie_factors(basis, gen, r)
S = lie_scores(qq, kk, Q, G, Cn, N)[0, 0]
A = torch.eye(E, dtype=dt) + Q[0, 0].transpose(-1, -2) @ G[0, 0] @ Q[0, 0]   # [C*N, E, E]
err = 0.
for c in range(Cn):
    for i in range(N):
        for c2 in range(Cn):
            for j in range(i + 1):
                P_ = torch.eye(E, dtype=dt)
                for s in range(i, j, -1): P_ = P_ @ A[c2 * N + s]
                err = max(err, float((qq[0, 0, c * N + i] @ P_ @ kk[0, 0, c2 * N + j] - S[c * N + i, c2 * N + j]).abs()))
print('3b lie_scores vs explicit products', err); assert err < 1e-10
sys.path.insert(0, '../panda')
from panda.patchtst.lie_pos import lowrank_scores                          # noqa: E402
N1 = 9
q1, k1 = torch.randn(1, 1, N1, E, dtype=dt), torch.randn(1, 1, N1, E, dtype=dt)
Q1, G1 = lie_factors(torch.randn(1, 1, N1, r, E, dtype=dt), torch.randn(1, 1, N1, r * (r - 1) // 2 + r + 1, dtype=dt), r)
S1 = lie_scores(q1, k1, Q1, G1, 1, N1)[0, 0]
S2 = lowrank_scores(q1[0], k1[0], Q1[0], G1[0])[0]
e = float((S1 - S2).tril().abs().max())
print('3c C=1 vs panda lowrank_scores (causal half)', e); assert e < 1e-10
a = TimeAttention(True, attention_dropout=0.0, d_model=D, num_heads=Hh, pos='lie').to(dt)
a(q, k, v, None, Cn, N, x=x)[0].pow(2).sum().backward()
g = [float(p.grad.abs().sum()) for p in (a.lie_basis_proj.weight, a.lie_gen_proj.weight)]
print('3d grads lie_basis/lie_gen', g); assert min(g) > 0

# 4 PaTH refactor
ww = torch.nn.functional.normalize(torch.randn(1, 1, Cn * N, E, dtype=dt), dim=-1)
bb = 2 * torch.rand(1, 1, Cn * N, dtype=dt)
S = path_scores(qq, kk, ww, bb, Cn, N)[0, 0]
err = 0.
for c in range(Cn):
    for i in range(N):
        for c2 in range(Cn):
            for j in range(i + 1):
                P_ = torch.eye(E, dtype=dt)
                for s in range(i, j, -1):
                    w_ = ww[0, 0, c2 * N + s]; P_ = P_ @ (torch.eye(E, dtype=dt) - bb[0, 0, c2 * N + s] * torch.outer(w_, w_))
                err = max(err, float((qq[0, 0, c * N + i] @ P_ @ kk[0, 0, c2 * N + j] - S[c * N + i, c2 * N + j]).abs()))
print('4 path_scores vs explicit products', err); assert err < 1e-10

# 5 residual model
from models.timer_xl import Model                                           # noqa: E402
for pos in ('rope', 'nope', 'path', 'lie'):
    cfg = SimpleNamespace(input_token_len=96, d_model=32, output_attention=False, dropout=0.0, n_heads=4, covariate=False,
                          flash_attention=False, pos=pos, e_layers=2, d_ff=64, activation='relu', output_token_len=96,
                          use_norm=True, residual=True)
    torch.manual_seed(1)
    m = Model(cfg).double().eval()
    cfg2 = SimpleNamespace(**{**vars(cfg), 'residual': False})
    torch.manual_seed(1)
    m2 = Model(cfg2).double().eval()
    x = torch.randn(2, 672, 3, dtype=dt); R = torch.randn(2, 768, 3, dtype=dt)
    d_direct = float((m(x, None, None) - m2(x, None, None)).abs().max())
    # causal: lookback-token hidden states do not depend on R
    hs = {}
    hk = m.blocks.register_forward_hook(lambda mod, i, o: hs.setdefault('h', []).append(o[0]))
    m(x, None, None, R); m(x, None, None, R + torch.randn_like(R)); hk.remove()
    h1, h2 = (h.reshape(2, 3, 15, -1)[:, :, :7] for h in hs['h'])
    d_causal = float((h1 - h2).abs().max())
    m.train()
    m(x, None, None, R).pow(2).sum().backward()
    g = float(m.r_embedding.weight.grad.abs().sum())
    torch.nn.init.zeros_(m.head.weight); torch.nn.init.zeros_(m.head.bias)
    d_zero = float((m(x, None, None, R) - R).abs().max())
    print(f'5 {pos}: direct unchanged {d_direct:.1e} | R->lookback tokens {d_causal:.1e} | grad r_emb {g:.2e} | zero head y=R {d_zero:.1e}')
    assert d_direct == 0 and d_causal < 1e-12 and g > 0 and d_zero < 1e-12

# 6 datasets
from data_provider.data_loader import RetrDirect, RetrResidual             # noqa: E402
for fp, rp in (('ETTh1.csv', './dataset/ETT-small/'), ('weather.csv', './dataset/weather/')):
    for flag, H in (('train', 96), ('val', 96), ('test', 96), ('test', 720)):
        d1 = RetrDirect(rp, flag=flag, size=[672, 96, H], data_path=fp)
        d2 = RetrResidual(rp, flag=flag, size=[672, 96, H], data_path=fp)
        assert len(d1) == len(d2)
        for i in (0, len(d2) // 2, len(d2) - 1):
            x1 = d1[i][0]; x2, y2, mk, t = d2[i]
            assert t == d1.origin(i) and t >= 2048 and np.array_equal(x1, x2) and np.allclose(x2, d2.full[t - 672:t])
            n = int(mk.sum()); assert n == min(768, d2.b2 - t) and n >= H and np.allclose(y2[:n], d2.full[t:t + n]) and not y2[n:].any()
        print(f'6 {fp} {flag} H{H}: n {len(d2)} first origin {d2.origin(0)} idx0 {d2.idx0}')
print('ALL OK')
