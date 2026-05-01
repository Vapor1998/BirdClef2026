# ==========================================
# FILE: inference/submission.py
# ==========================================

import numpy as np
import pandas as pd

from config import CFG, N_WINDOWS
from data.loader import PRIMARY_LABELS, N_CLASSES, N_WINDOWS

from inference.perch import (
    CLASS_NAME_MAP,
    TEXTURE_TAXA
)

from postprocess.calibration import (
    optimize_per_class_thresholds,
    apply_per_class_thresholds,
    file_level_confidence_scale,
    rank_aware_scaling
)

from postprocess.smoothing import (
    delta_shift_smooth
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def sigmoid(x):

    x = np.clip(x, -30, 30)

    return 1.0 / (
        1.0 + np.exp(-x)
    )


# --------------------------------------------------
# BUILD SUBMISSION
# --------------------------------------------------

def build_submission(
    final_test_scores,
    meta_test,
    test_paths,
    mode="submit",
    oof_proto_flat=None,
    Y_FULL=None
):

    # -----------------------------------
    # Threshold tuning
    # -----------------------------------

    thresholds = np.full(
        N_CLASSES,
        0.5,
        dtype=np.float32
    )

    if (
        mode == "train" and
        oof_proto_flat is not None and
        Y_FULL is not None
    ):

        print(
            "Optimizing thresholds..."
        )

        thresholds = (
            optimize_per_class_thresholds(
                oof_proto_flat,
                Y_FULL,
                thresholds=CFG["threshold_grid"]
            )
        ).astype(np.float32)

    else:

        print(
            "Using default thresholds."
        )

    # -----------------------------------
    # Temperature scaling
    # -----------------------------------

    temp_cfg = CFG["temperature"]

    T_AVES = temp_cfg["aves"]
    T_TEXTURE = temp_cfg["texture"]

    class_temp = np.ones(
        N_CLASSES,
        dtype=np.float32
    ) * T_AVES

    for i, label in enumerate(
        PRIMARY_LABELS
    ):

        cname = CLASS_NAME_MAP.get(
            label,
            "Aves"
        )

        if cname in TEXTURE_TAXA:
            class_temp[i] = T_TEXTURE

    probs = sigmoid(
        final_test_scores /
        class_temp[None, :]
    )

    # -----------------------------------
    # File confidence scaling
    # -----------------------------------

    top_k = CFG.get(
        "file_level_top_k",
        0
    )

    if top_k > 0:

        probs = file_level_confidence_scale(
            probs,
            n_windows=N_WINDOWS,
            top_k=top_k
        )

    # -----------------------------------
    # Rank aware scaling
    # -----------------------------------

    if CFG.get(
        "rank_aware_scale",
        False
    ):

        probs = rank_aware_scaling(
            probs,
            n_windows=N_WINDOWS,
            power=CFG.get(
                "rank_aware_power",
                0.5
            )
        )

    # -----------------------------------
    # Delta smoothing
    # -----------------------------------

    alpha = CFG.get(
        "delta_shift_alpha",
        0.0
    )

    if alpha > 0:

        probs = delta_shift_smooth(
            probs,
            n_windows=N_WINDOWS,
            alpha=alpha
        )

    # -----------------------------------
    # Threshold sharpening
    # -----------------------------------

    probs = apply_per_class_thresholds(
        probs,
        thresholds
    )

    probs = np.clip(
        probs,
        0.0,
        1.0
    )

    # -----------------------------------
    # Build CSV
    # -----------------------------------

    submission = pd.DataFrame(
        probs,
        columns=PRIMARY_LABELS
    )

    submission.insert(
        0,
        "row_id",
        meta_test["row_id"].values
    )

    submission[
        PRIMARY_LABELS
    ] = submission[
        PRIMARY_LABELS
    ].astype(np.float32)

    expected_rows = (
        len(test_paths) *
        N_WINDOWS
    )

    assert len(submission) == expected_rows

    submission.to_csv(
        "submission.csv",
        index=False
    )

    print("Saved submission.csv")
    print(
        "Shape:",
        submission.shape
    )

    print(
        "Range:",
        probs.min(),
        probs.max()
    )

    return submission