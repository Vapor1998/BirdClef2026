# ==========================================
# FILE: metrics/diagnostics.py
# ==========================================

from config import CFG


# --------------------------------------------------
# PROBE GRID DIAGNOSTICS
# --------------------------------------------------

def print_probe_grid_diagnostics(
    grid_results,
    mode="train"
):

    if mode == "train":

        if grid_results is not None and len(grid_results) > 0:

            best_row = grid_results.iloc[0]

            print(
                f"Best honest OOF probe AUC: "
                f"{best_row['probe_oof_auc']:.6f}"
            )

            print(
                f"Delta over honest OOF baseline: "
                f"{best_row['delta']:.6f}"
            )

        else:

            print(
                "No probe grid results available."
            )

    else:

        print(
            "Skipping train diagnostics "
            "in submit mode."
        )