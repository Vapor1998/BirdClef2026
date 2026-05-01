# ==========================================
# FILE: features/oof_stacking.py
# ==========================================

import numpy as np

from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm

from config import CFG
from priors.tables import (
    fit_prior_tables,
    fuse_scores_with_tables
)
from metrics.scoring import macro_auc_skip_empty


# --------------------------------------------------
# BUILD OOF BASE + PRIOR FEATURES
# --------------------------------------------------

def build_oof_base_prior(
    scores_full_raw,
    meta_full,
    sc_clean,
    Y_SC,
    n_splits=5,
    verbose=True
):

    groups_full = meta_full["filename"].to_numpy()

    gkf = GroupKFold(
        n_splits=n_splits
    )

    oof_base = np.zeros_like(
        scores_full_raw,
        dtype=np.float32
    )

    oof_prior = np.zeros_like(
        scores_full_raw,
        dtype=np.float32
    )

    fold_id = np.full(
        len(meta_full),
        -1,
        dtype=np.int16
    )

    splits = list(
        gkf.split(
            scores_full_raw,
            groups=groups_full
        )
    )

    iterator = tqdm(
        splits,
        desc="OOF folds",
        disable=not verbose
    )

    for fold, (tr_idx, va_idx) in enumerate(iterator, 1):

        tr_idx = np.sort(tr_idx)
        va_idx = np.sort(va_idx)

        val_files = set(
            meta_full.iloc[va_idx]["filename"]
            .tolist()
        )

        # Fold-safe prior tables
        prior_mask = ~sc_clean[
            "filename"
        ].isin(val_files).values

        prior_df_fold = sc_clean.loc[
            prior_mask
        ].reset_index(drop=True)

        Y_prior_fold = Y_SC[prior_mask]

        tables = fit_prior_tables(
            prior_df_fold,
            Y_prior_fold
        )

        va_base, va_prior = (
            fuse_scores_with_tables(
                scores_full_raw[va_idx],
                sites=meta_full.iloc[va_idx]["site"].to_numpy(),
                hours=meta_full.iloc[va_idx]["hour_utc"].to_numpy(),
                tables=tables
            )
        )

        oof_base[va_idx] = va_base
        oof_prior[va_idx] = va_prior
        fold_id[va_idx] = fold

    return (
        oof_base,
        oof_prior,
        fold_id
    )


# --------------------------------------------------
# CACHE OR BUILD
# --------------------------------------------------

def load_or_build_oof_meta_features(
    scores_full_raw,
    meta_full,
    sc_clean,
    Y_SC
):

    cache_path = (
        CFG["full_cache_work_dir"] /
        "full_oof_meta_features.npz"
    )

    if cache_path.exists():

        print("Loading OOF cache...")

        arr = np.load(cache_path)

        oof_base = arr["oof_base"]
        oof_prior = arr["oof_prior"]
        fold_id = arr["fold_id"]

    else:

        print("Building OOF features...")

        oof_base, oof_prior, fold_id = (
            build_oof_base_prior(
                scores_full_raw,
                meta_full,
                sc_clean,
                Y_SC,
                n_splits=5,
                verbose=CFG["verbose"]
            )
        )

        np.savez_compressed(
            cache_path,
            oof_base=oof_base,
            oof_prior=oof_prior,
            fold_id=fold_id
        )

        print("Saved OOF cache.")

    return oof_base, oof_prior, fold_id


# --------------------------------------------------
# REPORT AUC
# --------------------------------------------------

def report_oof_auc(
    Y_FULL,
    scores_full_raw,
    oof_base
):

    raw_auc = macro_auc_skip_empty(
        Y_FULL,
        scores_full_raw
    )

    oof_auc = macro_auc_skip_empty(
        Y_FULL,
        oof_base
    )

    print(f"Raw AUC : {raw_auc:.6f}")
    print(f"OOF AUC : {oof_auc:.6f}")