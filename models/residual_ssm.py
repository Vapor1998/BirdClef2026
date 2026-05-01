# ==========================================
# FILE: models/train_residual_ssm.py
# ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.protossm import SelectiveSSM


# --------------------------------------------------
# RESIDUAL SSM
# --------------------------------------------------

class ResidualSSM(nn.Module):

    def __init__(
        self,
        d_input=1536,
        d_scores=234,
        d_model=64,
        d_state=8,
        n_classes=234,
        n_windows=12,
        dropout=0.1,
        n_sites=20,
        meta_dim=8
    ):
        super().__init__()

        self.n_classes = n_classes
        self.d_model = d_model

        # --------------------------------
        # Project embeddings + scores
        # --------------------------------

        self.input_proj = nn.Sequential(
            nn.Linear(
                d_input + d_scores,
                d_model
            ),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # --------------------------------
        # Metadata
        # --------------------------------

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

        # --------------------------------
        # Positional encoding
        # --------------------------------

        self.pos_enc = nn.Parameter(
            torch.randn(
                1,
                n_windows,
                d_model
            ) * 0.02
        )

        # --------------------------------
        # Lightweight BiSSM
        # --------------------------------

        self.ssm_fwd = SelectiveSSM(
            d_model,
            d_state
        )

        self.ssm_bwd = SelectiveSSM(
            d_model,
            d_state
        )

        self.merge = nn.Linear(
            d_model * 2,
            d_model
        )

        self.norm = nn.LayerNorm(
            d_model
        )

        self.drop = nn.Dropout(
            dropout
        )

        # --------------------------------
        # Output corrections
        # --------------------------------

        self.output_head = nn.Linear(
            d_model,
            n_classes
        )

        nn.init.zeros_(
            self.output_head.weight
        )

        nn.init.zeros_(
            self.output_head.bias
        )

    # ------------------------------------
    # FORWARD
    # ------------------------------------

    def forward(
        self,
        emb,
        first_pass_scores,
        site_ids=None,
        hours=None
    ):

        B, T, _ = emb.shape

        x = torch.cat(
            [emb, first_pass_scores],
            dim=-1
        )

        h = self.input_proj(x)

        # metadata
        if (
            site_ids is not None and
            hours is not None
        ):

            s = self.site_emb(
                site_ids.clamp(
                    0,
                    self.site_emb.num_embeddings - 1
                )
            )

            hr = self.hour_emb(
                hours.clamp(0, 23)
            )

            meta = self.meta_proj(
                torch.cat(
                    [s, hr],
                    dim=-1
                )
            )

            h = h + meta.unsqueeze(1)

        h = h + self.pos_enc[:, :T]

        # BiSSM
        residual = h

        hf = self.ssm_fwd(h)

        hb = self.ssm_bwd(
            h.flip(1)
        ).flip(1)

        h = self.merge(
            torch.cat(
                [hf, hb],
                dim=-1
            )
        )

        h = self.drop(h)

        h = self.norm(
            h + residual
        )

        correction = self.output_head(h)

        return correction

    # ------------------------------------
    # PARAM COUNT
    # ------------------------------------

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )