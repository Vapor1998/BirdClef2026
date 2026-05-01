# ==========================================
# FILE: inference/score_fusion.py
# ==========================================

import numpy as np
import torch
import torch.nn.functional as F

from collections import defaultdict

from config import CFG, LOGS, N_WINDOWS
from data.loader import N_CLASSES, N_WINDOWS, FNAME_RE

from training.train_protossm import (
    reshape_to_files,
    get_file_metadata
)

from features.class_features import (
    build_class_features
)

from priors.tables import (
    fuse_scores_with_tables
)

from postprocess.smoothing import (
    delta_shift_smooth
)

from postprocess.calibration import (
    rank_aware_scaling
)

from inference.perch import (
    temporal_shift_tta
)


# --------------------------------------------------
# FINAL SCORE FUSION
# --------------------------------------------------

def run_score_fusion(
    meta_test,
    scores_test_raw,
    emb_test,
    model,
    probe_models,
    res_model,
    correction_weight,
    ensemble_weight_proto,
    site_to_idx,
    final_prior_tables,
    emb_scaler,
    emb_pca
):

    # -----------------------------------
    # Step 1: ProtoSSM inference
    # -----------------------------------

    emb_test_files, test_file_list = reshape_to_files(
        emb_test,
        meta_test
    )

    logits_test_files, _ = reshape_to_files(
        scores_test_raw,
        meta_test
    )

    test_site_ids, test_hours = get_file_metadata(
        meta_test,
        test_file_list,
        site_to_idx,
        CFG["proto_ssm"]["n_sites"]
    )

    emb_test_tensor = torch.tensor(
        emb_test_files,
        dtype=torch.float32
    )

    logits_test_tensor = torch.tensor(
        logits_test_files,
        dtype=torch.float32
    )

    test_site_tensor = torch.tensor(
        test_site_ids,
        dtype=torch.long
    )

    test_hour_tensor = torch.tensor(
        test_hours,
        dtype=torch.long
    )

    # TTA
    model.eval()

    shifts = CFG.get("tta_shifts", [0])

    if len(shifts) > 1:

        proto_scores = temporal_shift_tta(
            emb_test_files,
            logits_test_files,
            model,
            test_site_ids,
            test_hours,
            shifts=shifts
        )

    else:

        with torch.no_grad():

            proto_out, _, _ = model(
                emb_test_tensor,
                logits_test_tensor,
                site_ids=test_site_tensor,
                hours=test_hour_tensor
            )

            proto_scores = proto_out.numpy()

    proto_scores_flat = proto_scores.reshape(
        -1,
        N_CLASSES
    ).astype(np.float32)

    # -----------------------------------
    # Step 2: Prior fused scores
    # -----------------------------------

    test_base_scores, test_prior_scores = (
        fuse_scores_with_tables(
            scores_test_raw,
            sites=meta_test["site"].to_numpy(),
            hours=meta_test["hour_utc"].to_numpy(),
            tables=final_prior_tables
        )
    )

    # -----------------------------------
    # Step 3: Probe scores
    # -----------------------------------

    emb_scaled = emb_scaler.transform(
        emb_test
    )

    Z_TEST = emb_pca.transform(
        emb_scaled
    ).astype(np.float32)

    mlp_scores = test_base_scores.copy()

    alpha = float(
        CFG["frozen_best_probe"]["alpha"]
    )

    for cls_idx, clf in probe_models.items():

        X_cls = build_class_features(
            Z_TEST,
            raw_col=scores_test_raw[:, cls_idx],
            prior_col=test_prior_scores[:, cls_idx],
            base_col=test_base_scores[:, cls_idx]
        )

        if hasattr(clf, "predict_proba"):

            prob = clf.predict_proba(X_cls)[:, 1]

            pred = np.log(prob + 1e-7) - np.log(
                1 - prob + 1e-7
            )

        else:

            pred = clf.decision_function(X_cls)

        mlp_scores[:, cls_idx] = (
            (1 - alpha) *
            test_base_scores[:, cls_idx] +
            alpha * pred
        )

    # -----------------------------------
    # Step 4: Ensemble
    # -----------------------------------

    final_scores = (
        ensemble_weight_proto *
        proto_scores_flat +

        (1 - ensemble_weight_proto) *
        mlp_scores
    ).astype(np.float32)

    # -----------------------------------
    # Step 5: Residual correction
    # -----------------------------------

    if (
        res_model is not None and
        correction_weight > 0
    ):

        first_pass_files, _ = reshape_to_files(
            final_scores,
            meta_test
        )

        first_pass_tensor = torch.tensor(
            first_pass_files,
            dtype=torch.float32
        )

        res_model.eval()

        with torch.no_grad():

            corr = res_model(
                emb_test_tensor,
                first_pass_tensor,
                site_ids=test_site_tensor,
                hours=test_hour_tensor
            ).numpy()

        corr_flat = corr.reshape(
            -1,
            N_CLASSES
        )

        final_scores += (
            correction_weight *
            corr_flat
        )

    # -----------------------------------
    # Step 6: Postprocess
    # -----------------------------------

    final_scores = delta_shift_smooth(
        final_scores
    )

    final_scores = rank_aware_scaling(
        final_scores
    )

    # -----------------------------------
    # Diagnostics
    # -----------------------------------

    logs = {}

    logs["mean_score"] = float(
        final_scores.mean()
    )

    logs["max_score"] = float(
        final_scores.max()
    )

    LOGS["test_inference"] = logs

    return {
        "final_scores": final_scores,
        "meta_test": meta_test
    }