"""PAT-317 FoX checks (run: python -m pat317.test_fox from the OpenLTM root).
1. f = 1 -> 'fox' == 'nope' exactly (same q/k/v and shared params).
2. fox_bias == brute-force sum_{s=j+1}^{i} log f_{c',s} along the key variable's stream, for every (query, key) pair (C = 3).
3. 'fox' output == explicit softmax(scale*(qk + official bias/mask) + brute-force FoX bias) v.
4. Gradients reach fgate_proj in 'fox'.
"""
import torch
from einops import repeat

from layers.SelfAttention_Family import TimeAttention, fox_bias
from utils.masking import TimerMultivariateMask

torch.manual_seed(0)
dt = torch.float64
B, Hh, E = 2, 2, 8
D = Hh * E


def make(pos):
    return TimeAttention(True, attention_dropout=0.0, d_model=D, num_heads=Hh, pos=pos).to(dt).eval()


def data(C, N):
    q, k, v = (torch.randn(B, C * N, Hh, E, dtype=dt) for _ in range(3))
    return q, k, v, torch.randn(B, C * N, D, dtype=dt)


def f_one(a):
    torch.nn.init.zeros_(a.fgate_proj.weight)
    torch.nn.init.constant_(a.fgate_proj.bias, 1e4)                    # logsigmoid -> 0 exactly in float64


# 1
C, N = 3, 5
q, k, v, x = data(C, N)
fox, nope = make('fox'), make('nope')
nope.attn_bias.load_state_dict(fox.attn_bias.state_dict())
f_one(fox)
d1 = float((fox(q, k, v, None, C, N, x=x)[0] - nope(q, k, v, None, C, N)[0]).abs().max())
print('1 f=1: fox vs nope', d1)
assert d1 == 0.0

# 2
C, N = 3, 6
logf = torch.nn.functional.logsigmoid(torch.randn(B, Hh, C * N, dtype=dt))
Bz = fox_bias(logf, C, N)
err = 0.0
for b in range(B):
    for h in range(Hh):
        for c in range(C):
            for i in range(N):
                for c2 in range(C):
                    for j in range(N):
                        ref = sum(float(logf[b, h, c2 * N + s]) for s in range(j + 1, i + 1)) if j <= i else 0.0
                        err = max(err, abs(float(Bz[b, h, c * N + i, c2 * N + j]) - ref))
print('2 fox_bias vs brute force max|diff|', err)
assert err < 1e-12

# 3
C, N = 2, 4
q, k, v, x = data(C, N)
fox = make('fox')
o = fox(q, k, v, None, C, N, x=x)[0]
lf = torch.nn.functional.logsigmoid(fox.fgate_proj(x)).permute(0, 2, 1)
bf = torch.zeros(B, Hh, C * N, C * N, dtype=dt)
for c in range(C):
    for i in range(N):
        for c2 in range(C):
            for j in range(i + 1):
                bf[:, :, c * N + i, c2 * N + j] = lf[:, :, c2 * N + j + 1: c2 * N + i + 1].sum(-1)
qr, kr = (t.permute(0, 2, 1, 3) for t in (q, k))
vid = repeat(repeat(torch.arange(C), 'C -> (C n)', n=N), 'L -> b h L', b=B, h=1)
m = fox.attn_bias(vid, vid).masked_fill(TimerMultivariateMask(B, C, N).mask, float('-inf'))
ref = torch.einsum('bhls,bshd->blhd', torch.softmax(E ** -0.5 * (torch.einsum('bhle,bhse->bhls', qr, kr) + m) + bf, -1), v)
d3 = float((o - ref).abs().max())
print('3 fox vs explicit formula max|diff|', d3)
assert d3 < 1e-12

# 4
for pos in ('fox',):
    a = make(pos).train()
    a(q, k, v, None, C, N, x=x)[0].square().sum().backward()
    g = {n: float(p.grad.abs().sum()) for n, p in a.named_parameters() if n.split('.')[0] in ('fgate_proj', 'w_proj', 'beta_proj')}
    print('4', pos, 'grads', g)
    assert all(val > 0 for val in g.values()) and any(n.startswith('fgate') for n in g)
print('all ok')
