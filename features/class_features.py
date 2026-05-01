# ==========================================
# FILE: features/class_features.py
# ==========================================

import numpy as np

from tqdm.auto import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold

try:
    from lightgbm import LGBMClassifier
    _LGBM_AVAILABLE = True
except ImportError:
    _LGBM_AVAILABLE = False

from config import CFG

from features.sequence import seq_features_1d

from priors.tables import (
    fit_prior_tables,
    fuse_scores_with_tables
)

from metrics.scoring import macro_auc_skip_empty


# --------------------------------------------------
# FEATURE BUILDER
# --------------------------------------------------

def build_class_features(
    emb_proj,
    raw_col,
    prior_col,
    base_col
):

    prev_base, next_base, mean_base, max_base, std_base = (
        seq_features_1d(base_col)
    )

    diff_mean = base_col - mean_base
    diff_prev = base_col - prev_base
    diff_next = base_col - next_base

    feats = np.concatenate([

        emb_proj,

        raw_col[:, None],
        prior_col[:, None],
        base_col[:, None],

        prev_base[:, None],
        next_base[:, None],
        mean_base[:, None],
        max_base[:, None],
        std_base[:, None],

        diff_mean[:, None],
        diff_prev[:, None],
        diff_next[:, None],

        (raw_col * prior_col)[:, None],
        (raw_col * base_col)[:, None],
        (prior_col * base_col)[:, None],

    ], axis=1)

    return feats.astype(np.float32)


# --------------------------------------------------
# MAIN OOF PROBE
# --------------------------------------------------

def run_oof_embedding_probe(
    scores_raw,
    emb,
    meta_df,
    y_true,
    sc_clean,
    Y_SC,
    pca_dim=64,
    min_pos=8,
    C=0.25,
    alpha=0.5
):

    groups = meta_df["filename"].to_numpy()

    gkf = GroupKFold(n_splits=5)

    oof_base = np.zeros_like(scores_raw)
    oof_final = np.zeros_like(scores_raw)

    modeled_counts = np.zeros(
        scores_raw.shape[1],
        dtype=np.int32
    )

    split_list = list(
        gkf.split(scores_raw, groups=groups)
    )

    for fold, (tr_idx, va_idx) in enumerate(
        tqdm(
            split_list,
            desc="Embedding Probe Folds",
            disable=not CFG["verbose"]
        ),
        1
    ):

        val_files = set(
            meta_df.iloc[va_idx]["filename"]
            .tolist()
        )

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

        base_tr, prior_tr = fuse_scores_with_tables(
            scores_raw[tr_idx],
            meta_df.iloc[tr_idx]["site"].to_numpy(),
            meta_df.iloc[tr_idx]["hour_utc"].to_numpy(),
            tables
        )

        base_va, prior_va = fuse_scores_with_tables(
            scores_raw[va_idx],
            meta_df.iloc[va_idx]["site"].to_numpy(),
            meta_df.iloc[va_idx]["hour_utc"].to_numpy(),
            tables
        )

        oof_base[va_idx] = base_va
        oof_final[va_idx] = base_va

        # ------------------------------
        # PCA Embeddings
        # ------------------------------

        scaler = StandardScaler()

        emb_tr = scaler.fit_transform(emb[tr_idx])
        emb_va = scaler.transform(emb[va_idx])

        n_comp = min(
            pca_dim,
            emb_tr.shape[0] - 1,
            emb_tr.shape[1]
        )

        pca = PCA(n_components=n_comp)

        Z_tr = pca.fit_transform(emb_tr)
        Z_va = pca.transform(emb_va)

        valid_classes = np.where(
            y_true[tr_idx].sum(axis=0) >= min_pos
        )[0]

        for cls_idx in valid_classes:

            y_tr = y_true[tr_idx, cls_idx]

            if y_tr.sum() == 0:
                continue

            X_tr = build_class_features(
                Z_tr,
                scores_raw[tr_idx, cls_idx],
                prior_tr[:, cls_idx],
                base_tr[:, cls_idx]
            )

            X_va = build_class_features(
                Z_va,
                scores_raw[va_idx, cls_idx],
                prior_va[:, cls_idx],
                base_va[:, cls_idx]
            )

            backend = CFG["probe_backend"]

            # --------------------------
            # Choose model
            # --------------------------

            if backend == "mlp":

                clf = MLPClassifier(
                    **CFG["mlp_params"]
                )

                clf.fit(X_tr, y_tr)

                pred = clf.predict_proba(X_va)[:, 1]

                pred = np.log(pred + 1e-7) - np.log(1 - pred + 1e-7)

            else:

                clf = LogisticRegression(
                    C=C,
                    max_iter=400,
                    class_weight="balanced"
                )

                clf.fit(X_tr, y_tr)

                pred = clf.decision_function(X_va)

            oof_final[va_idx, cls_idx] = (
                (1 - alpha) *
                base_va[:, cls_idx] +
                alpha * pred
            )

            modeled_counts[cls_idx] += 1

    score_base = macro_auc_skip_empty(
        y_true,
        oof_base
    )

    score_final = macro_auc_skip_empty(
        y_true,
        oof_final
    )

    return {
        "oof_base": oof_base,
        "oof_final": oof_final,
        "modeled_counts": modeled_counts,
        "score_base": score_base,
        "score_final": score_final,
    }