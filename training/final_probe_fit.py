# ==========================================
# FILE: training/final_probe_fit.py
# ==========================================

import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from config import CFG

from features.class_features import (
    run_oof_embedding_probe
)

from priors.tables import (
    fit_prior_tables
)

from data.loader import load_training_metadata
data = load_training_metadata()

# --------------------------------------------------
# FINAL FIT
# --------------------------------------------------

def run_final_probe_fit(
    BEST_PROBE,
    scores_full_raw,
    emb_full,
    meta_full,
    Y_FULL,
    sc_clean,
    Y_SC,
    baseline_oof_auc=None,
    mode="train"
):

    # -----------------------------------
    # Freeze params if missing
    # -----------------------------------

    if BEST_PROBE is None:
        BEST_PROBE = CFG["frozen_best_probe"]

    print("Final BEST_PROBE =", BEST_PROBE)

    # -----------------------------------
    # Optional rerun diagnostics
    # -----------------------------------

    BEST_OOF_RESULT = None

    if mode == "train":

        BEST_OOF_RESULT = run_oof_embedding_probe(
            scores_raw=scores_full_raw,
            emb=emb_full,
            meta_df=meta_full,
            y_true=Y_FULL,
            #Y_FULL=Y_FULL,
            sc_clean=data["sc_clean"],
            Y_SC=data["Y_SC"],
            pca_dim=int(BEST_PROBE["pca_dim"]),
            min_pos=int(BEST_PROBE["min_pos"]),
            C=float(BEST_PROBE["C"]),
            alpha=float(BEST_PROBE["alpha"])
        )

        print(
            "OOF baseline AUC:",
            BEST_OOF_RESULT["score_base"]
        )

        print(
            "OOF probe AUC:",
            BEST_OOF_RESULT["score_final"]
        )

    # -----------------------------------
    # Fit priors on all labeled data
    # -----------------------------------

    final_prior_tables = fit_prior_tables(
        sc_clean.reset_index(drop=True),
        Y_SC
    )

    print("Built final prior tables.")

    if baseline_oof_auc is not None:
        print(
            "Baseline OOF AUC:",
            baseline_oof_auc
        )

    # -----------------------------------
    # Fit scaler
    # -----------------------------------

    emb_scaler = StandardScaler()

    emb_scaled = emb_scaler.fit_transform(
        emb_full
    )

    # -----------------------------------
    # Fit PCA
    # -----------------------------------

    n_comp = min(
        int(BEST_PROBE["pca_dim"]),
        emb_scaled.shape[0] - 1,
        emb_scaled.shape[1]
    )

    emb_pca = PCA(
        n_components=n_comp
    )

    Z_FULL = emb_pca.fit_transform(
        emb_scaled
    ).astype(np.float32)

    print("emb_full:", emb_full.shape)
    print("Z_FULL:", Z_FULL.shape)

    print(
        "Explained variance:",
        emb_pca.explained_variance_ratio_.sum()
    )

    return {
        "BEST_PROBE": BEST_PROBE,
        "BEST_OOF_RESULT": BEST_OOF_RESULT,
        "final_prior_tables": final_prior_tables,
        "emb_scaler": emb_scaler,
        "emb_pca": emb_pca,
        "Z_FULL": Z_FULL
    }