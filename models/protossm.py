# ==========================================
# FILE: models/protossm.py
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# SELECTIVE SSM
# --------------------------------------------------

class SelectiveSSM(nn.Module):

    def __init__(self, d_model, d_state=16, d_conv=4):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state

        self.in_proj = nn.Linear(
            d_model,
            2 * d_model,
            bias=False
        )

        self.conv1d = nn.Conv1d(
            d_model,
            d_model,
            d_conv,
            padding=d_conv - 1,
            groups=d_model
        )

        self.dt_proj = nn.Linear(
            d_model,
            d_model
        )

        A = torch.arange(
            1,
            d_state + 1,
            dtype=torch.float32
        )

        A = A.unsqueeze(0).expand(
            d_model,
            -1
        )

        self.A_log = nn.Parameter(
            torch.log(A)
        )

        self.D = nn.Parameter(
            torch.ones(d_model)
        )

        self.B_proj = nn.Linear(
            d_model,
            d_state,
            bias=False
        )

        self.C_proj = nn.Linear(
            d_model,
            d_state,
            bias=False
        )

    def forward(self, x):

        B, T, D = x.shape

        xz = self.in_proj(x)

        x_ssm, z = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(
            x_ssm.transpose(1, 2)
        )[:, :, :T].transpose(1, 2)

        x_conv = F.silu(x_conv)

        dt = F.softplus(
            self.dt_proj(x_conv)
        )

        A = -torch.exp(self.A_log)

        Bv = self.B_proj(x_conv)
        Cv = self.C_proj(x_conv)

        h = torch.zeros(
            B,
            D,
            self.d_state,
            device=x.device
        )

        ys = []

        for t in range(T):

            dt_t = dt[:, t, :]

            dA = torch.exp(
                A[None] *
                dt_t[:, :, None]
            )

            dB = (
                dt_t[:, :, None] *
                Bv[:, t, None, :]
            )

            h = h * dA + x[:, t, :, None] * dB

            y_t = (
                h * Cv[:, t, None, :]
            ).sum(-1)

            ys.append(y_t)

        y = torch.stack(ys, dim=1)

        return y + x * self.D[None, None, :]


# --------------------------------------------------
# CROSS ATTENTION
# --------------------------------------------------

class TemporalCrossAttention(nn.Module):

    def __init__(
        self,
        d_model,
        n_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )

        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):

        res = x

        x = self.norm1(x)

        out, _ = self.attn(x, x, x)

        x = res + out

        res = x

        x = self.norm2(x)

        x = res + self.ffn(x)

        return x


# --------------------------------------------------
# PROTO SSM MODEL
# --------------------------------------------------

class ProtoSSMv2(nn.Module):

    def __init__(
        self,
        d_input=1536,
        d_model=192,
        d_state=16,
        n_ssm_layers=2,
        n_classes=234,
        n_windows=12,
        dropout=0.2,
        n_sites=20,
        meta_dim=16,
        use_cross_attn=True,
        cross_attn_heads=4
    ):
        super().__init__()

        self.n_classes = n_classes
        self.d_model = d_model

        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.pos_enc = nn.Parameter(
            torch.randn(
                1,
                n_windows,
                d_model
            ) * 0.02
        )

        self.site_emb = nn.Embedding(
            n_sites,
            meta_dim
        )

        self.hour_emb = nn.Embedding(
            24,
            meta_dim
        )

        self.meta_proj = nn.Linear(
            meta_dim * 2,
            d_model
        )

        self.ssm_fwd = nn.ModuleList()
        self.ssm_bwd = nn.ModuleList()
        self.merge = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(n_ssm_layers):

            self.ssm_fwd.append(
                SelectiveSSM(d_model, d_state)
            )

            self.ssm_bwd.append(
                SelectiveSSM(d_model, d_state)
            )

            self.merge.append(
                nn.Linear(
                    d_model * 2,
                    d_model
                )
            )

            self.norms.append(
                nn.LayerNorm(d_model)
            )

        self.drop = nn.Dropout(dropout)

        self.use_cross_attn = use_cross_attn

        if use_cross_attn:
            self.cross_attn = TemporalCrossAttention(
                d_model,
                cross_attn_heads,
                dropout
            )

        self.prototypes = nn.Parameter(
            torch.randn(
                n_classes,
                d_model
            ) * 0.02
        )

        self.proto_temp = nn.Parameter(
            torch.tensor(5.0)
        )

        self.class_bias = nn.Parameter(
            torch.zeros(n_classes)
        )

        self.fusion_alpha = nn.Parameter(
            torch.zeros(n_classes)
        )

    def forward(
        self,
        emb,
        perch_logits=None,
        site_ids=None,
        hours=None
    ):

        B, T, _ = emb.shape

        h = self.input_proj(emb)

        h = h + self.pos_enc[:, :T]

        if site_ids is not None:

            s = self.site_emb(site_ids)
            hr = self.hour_emb(hours)

            meta = self.meta_proj(
                torch.cat([s, hr], dim=-1)
            )

            h = h + meta[:, None, :]

        for fwd, bwd, merge, norm in zip(
            self.ssm_fwd,
            self.ssm_bwd,
            self.merge,
            self.norms
        ):

            res = h

            hf = fwd(h)

            hb = bwd(
                h.flip(1)
            ).flip(1)

            h = merge(
                torch.cat([hf, hb], dim=-1)
            )

            h = self.drop(h)

            h = norm(h + res)

        if self.use_cross_attn:
            h = self.cross_attn(h)

        h_norm = F.normalize(h, dim=-1)

        p_norm = F.normalize(
            self.prototypes,
            dim=-1
        )

        temp = F.softplus(
            self.proto_temp
        )

        sim = torch.matmul(
            h_norm,
            p_norm.T
        ) * temp + self.class_bias

        if perch_logits is not None:

            alpha = torch.sigmoid(
                self.fusion_alpha
            )[None, None, :]

            logits = (
                alpha * sim +
                (1 - alpha) * perch_logits
            )

        else:
            logits = sim

        return logits, None, h

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )