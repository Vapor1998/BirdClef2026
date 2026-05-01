# ==========================================
# FILE: training/probe_tuning.py
# ==========================================

import json
import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from config import CFG
from features.class_features import run_oof_embedding_probe


# --------------------------------------------------
# MAIN PROBE TUNER
# --------------------------------------------------

def run_probe_tuning(
    scores_full_raw,
    emb_full,
    meta_full,
    Y_FULL,
    sc_clean,
    Y_SC
):

    grid_results = None
    BEST_PROBE = None

    # --------------------------------------
    # QUICK CHECK
    # --------------------------------------

    if CFG["run_probe_check"]:

        probe_result = run_oof_embedding_probe(
            scores_raw=scores_full_raw,
            emb=emb_full,
            meta_df=meta_full,
            y_true=Y_FULL,
            sc_clean = sc_clean,
            Y_SC = Y_SC,
            pca_dim=64,
            min_pos=8,
            C=0.25,
            alpha=0.5
        )

        print(
            f"Baseline AUC: "
            f"{probe_result['score_base']:.6f}"
        )

        print(
            f"Probe AUC: "
            f"{probe_result['score_final']:.6f}"
        )

        modeled = np.where(
            probe_result["modeled_counts"] > 0
        )[0]

        print("Modeled classes:", len(modeled))

    # --------------------------------------
    # GRID SEARCH
    # --------------------------------------

    if CFG["run_probe_grid"]:

        param_grid = [

            {"pca_dim": 32, "min_pos": 8,  "C": 0.25, "alpha": 0.4},
            {"pca_dim": 64, "min_pos": 8,  "C": 0.25, "alpha": 0.4},
            {"pca_dim": 64, "min_pos": 8,  "C": 0.25, "alpha": 0.5},
            {"pca_dim": 64, "min_pos": 12, "C": 0.25, "alpha": 0.4},
            {"pca_dim": 96, "min_pos": 8,  "C": 0.25, "alpha": 0.4},
            {"pca_dim": 64, "min_pos": 8,  "C": 0.50, "alpha": 0.4},

        ]

        rows = []

        for params in tqdm(
            param_grid,
            desc="Probe Grid",
            disable=not CFG["verbose"]
        ):

            out = run_oof_embedding_probe(
                scores_raw=scores_full_raw,
                emb=emb_full,
                meta_df=meta_full,
                y_true=Y_FULL,
                sc_clean=sc_clean,
                Y_SC=Y_SC,
                pca_dim=params["pca_dim"],
                min_pos=params["min_pos"],
                C=params["C"],
                alpha=params["alpha"]
            )

            rows.append({

                **params,

                "baseline_oof_auc":
                    out["score_base"],

                "probe_oof_auc":
                    out["score_final"],

                "delta":
                    out["score_final"] -
                    out["score_base"],

                "n_modeled_classes":
                    int(
                        (
                            out["modeled_counts"] > 0
                        ).sum()
                    )
            })

        grid_results = (
            pd.DataFrame(rows)
            .sort_values(
                "probe_oof_auc",
                ascending=False
            )
            .reset_index(drop=True)
        )

        best = grid_results.iloc[0]

        BEST_PROBE = {

            "pca_dim":
                int(best["pca_dim"]),

            "min_pos":
                int(best["min_pos"]),

            "C":
                float(best["C"]),

            "alpha":
                float(best["alpha"]),
        }

        # Save best params
        save_path = (
            CFG["full_cache_work_dir"] /
            "best_probe_params.json"
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        save_path.write_text(
            json.dumps(
                BEST_PROBE,
                indent=2
            )
        )

        # Save table
        csv_path = (
            CFG["full_cache_work_dir"] /
            "probe_grid_results.csv"
        )

        grid_results.to_csv(
            csv_path,
            index=False
        )

        print("Saved probe grid.")

    else:

        BEST_PROBE = CFG["frozen_best_probe"]

        print(
            "Using frozen params:"
        )

        print(BEST_PROBE)

    return BEST_PROBE, grid_results