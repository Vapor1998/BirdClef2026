# ==========================================
# FILE: priors/tables.py
# ==========================================

import numpy as np

from config import CFG
from postprocess.smoothing import (
    smooth_cols_fixed12,
    smooth_events_fixed12
)

from inference.perch import (
    idx_mapped_active_event,
    idx_mapped_active_texture,
    idx_selected_proxy_active_texture,
    idx_selected_prioronly_active_event,
    idx_selected_prioronly_active_texture,
    idx_unmapped_inactive,
    idx_active_texture,
    idx_active_event
)

BEST = CFG["best_fusion"]


# --------------------------------------------------
# FIT PRIOR TABLES
# --------------------------------------------------

def fit_prior_tables(prior_df, Y_prior):

    prior_df = prior_df.reset_index(drop=True)

    global_p = Y_prior.mean(axis=0).astype(np.float32)

    # ---------------- SITE ----------------

    site_keys = sorted(
        prior_df["site"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    site_to_i = {
        k: i for i, k in enumerate(site_keys)
    }

    site_n = np.zeros(len(site_keys))
    site_p = np.zeros(
        (len(site_keys), Y_prior.shape[1]),
        dtype=np.float32
    )

    for s in site_keys:

        i = site_to_i[s]

        mask = (
            prior_df["site"]
            .astype(str)
            .values == s
        )

        site_n[i] = mask.sum()

        site_p[i] = Y_prior[mask].mean(axis=0)

    # ---------------- HOUR ----------------

    hour_keys = sorted(
        prior_df["hour_utc"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    hour_to_i = {
        h: i for i, h in enumerate(hour_keys)
    }

    hour_n = np.zeros(len(hour_keys))
    hour_p = np.zeros(
        (len(hour_keys), Y_prior.shape[1]),
        dtype=np.float32
    )

    for h in hour_keys:

        i = hour_to_i[h]

        mask = (
            prior_df["hour_utc"]
            .astype(int)
            .values == h
        )

        hour_n[i] = mask.sum()

        hour_p[i] = Y_prior[mask].mean(axis=0)

    return {
        "global_p": global_p,
        "site_to_i": site_to_i,
        "site_n": site_n,
        "site_p": site_p,
        "hour_to_i": hour_to_i,
        "hour_n": hour_n,
        "hour_p": hour_p,
    }


# --------------------------------------------------
# PRIOR LOGITS
# --------------------------------------------------

def prior_logits_from_tables(
    sites,
    hours,
    tables,
    eps=1e-4
):

    n = len(sites)

    p = np.repeat(
        tables["global_p"][None, :],
        n,
        axis=0
    )

    for i in range(n):

        s = str(sites[i])
        h = int(hours[i])

        if s in tables["site_to_i"]:

            idx = tables["site_to_i"][s]

            p[i] = (
                0.7 * tables["site_p"][idx] +
                0.3 * p[i]
            )

        if h in tables["hour_to_i"]:

            idx = tables["hour_to_i"][h]

            p[i] = (
                0.7 * tables["hour_p"][idx] +
                0.3 * p[i]
            )

    np.clip(p, eps, 1 - eps, out=p)

    return np.log(p) - np.log1p(-p)


# --------------------------------------------------
# FUSE SCORES
# --------------------------------------------------

def fuse_scores_with_tables(
    base_scores,
    sites,
    hours,
    tables
):

    scores = base_scores.copy()

    prior = prior_logits_from_tables(
        sites,
        hours,
        tables
    )

    if len(idx_mapped_active_event):
        scores[:, idx_mapped_active_event] += (
            BEST["lambda_event"] *
            prior[:, idx_mapped_active_event]
        )

    if len(idx_mapped_active_texture):
        scores[:, idx_mapped_active_texture] += (
            BEST["lambda_texture"] *
            prior[:, idx_mapped_active_texture]
        )

    if len(idx_selected_proxy_active_texture):
        scores[:, idx_selected_proxy_active_texture] += (
            BEST["lambda_proxy_texture"] *
            prior[:, idx_selected_proxy_active_texture]
        )

    if len(idx_unmapped_inactive):
        scores[:, idx_unmapped_inactive] = -8.0

    scores = smooth_cols_fixed12(
        scores,
        idx_active_texture,
        alpha=BEST["smooth_texture"]
    )

    scores = smooth_events_fixed12(
        scores,
        idx_active_event,
        alpha=BEST["smooth_event"]
    )

    return scores.astype(np.float32), prior