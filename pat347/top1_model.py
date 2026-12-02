"""PAT-347 step 1 model: FreshCast top-1 + per-channel causal Timer-XL encoder over [d1 d2 d3 v1 v2 v3] (patch 32).
Timer-XL use_norm with the statistics of the current window X (mean, sqrt(var + 1e-5)): D / sd, (V - mu) / sd; output * sd + mu.
D and V have their own Linear(32, d) embeddings; Timer-XL TimerBlock (TimerLayer / AttentionLayer / TimeAttention, pos = path | rope | lie),
n_vars = 1 (causal mask); shared Linear(d, 32) head on the three v positions -> 96 steps.
arm 'full' = [d, v] (6 tokens), 'vonly' = [v] (3 tokens).
resid=True (direction 1): y_hat = V + sd * head(z), head zero-initialised, so training starts exactly at V (= FreshCast r)."""
import torch
from torch import nn

from layers.SelfAttention_Family import AttentionLayer, TimeAttention
from layers.Transformer_EncDec import TimerBlock, TimerLayer

P = 32


class Top1(nn.Module):
    def __init__(self, arm, pos, resid=False, d_model=1024, d_ff=2048, n_heads=8, e_layers=1, dropout=0.1, activation='relu'):
        super().__init__()
        assert arm in ('full', 'vonly') and pos in ('path', 'rope', 'lie')
        self.arm = arm
        self.emb_v = nn.Linear(P, d_model)
        if arm == 'full':
            self.emb_d = nn.Linear(P, d_model)
        self.blocks = TimerBlock([TimerLayer(AttentionLayer(TimeAttention(True, attention_dropout=dropout, d_model=d_model, num_heads=n_heads,
                                                                         pos=pos), d_model, n_heads),
                                             d_model, d_ff, dropout=dropout, activation=activation) for _ in range(e_layers)],
                                 norm_layer=nn.LayerNorm(d_model))
        self.head = nn.Linear(d_model, P)
        self.resid = resid
        if resid:
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, D, V, X):
        """D, V, X: [B, C, 96] (global-standardized space) -> y_hat [B, C, 96] in the same space."""
        B, C, T = V.shape
        mu = X.mean(-1, keepdim=True).detach()
        sd = torch.sqrt(torch.var(X, dim=-1, keepdim=True, unbiased=False) + 1e-5)
        tok = [self.emb_v(((V - mu) / sd).unfold(-1, P, P))]                     # B C 3 d
        if self.arm == 'full':
            tok = [self.emb_d((D / sd).unfold(-1, P, P))] + tok
        h = torch.cat(tok, 2).reshape(B * C, -1, tok[0].shape[-1])
        h, _ = self.blocks(h, n_vars=1, n_tokens=h.shape[1])
        out = self.head(h[:, -(T // P):]).reshape(B, C, T)
        return V + out * sd if self.resid else out * sd + mu
