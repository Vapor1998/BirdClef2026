# ==========================================
# FILE: inference/test_inference.py
# ==========================================

from config import CFG, BASE
from inference.perch import (
    infer_perch_with_embeddings
)


# --------------------------------------------------
# RUN TEST INFERENCE
# --------------------------------------------------

def run_test_inference():

    test_paths = sorted(
        (BASE / "test_soundscapes")
        .glob("*.ogg")
    )

    # ----------------------------------
    # Dry Run Fallback
    # ----------------------------------

    if len(test_paths) == 0:

        print(
            f"Hidden test not mounted."
        )

        print(
            f"Dry-run on first "
            f"{CFG['dryrun_n_files']} "
            f"train soundscapes."
        )

        test_paths = sorted(
            (BASE / "train_soundscapes")
            .glob("*.ogg")
        )[:CFG["dryrun_n_files"]]

    else:

        print(
            f"Hidden test files: "
            f"{len(test_paths)}"
        )

    # ----------------------------------
    # Perch Inference
    # ----------------------------------

    meta_test, scores_test_raw, emb_test = (
        infer_perch_with_embeddings(
            test_paths,
            batch_files=CFG["batch_files"],
            verbose=CFG["verbose"],
            proxy_reduce=CFG["proxy_reduce"]
        )
    )

    print(
        f"proxy_reduce used: "
        f"{CFG['proxy_reduce']!r}"
    )

    print("meta_test:", meta_test.shape)
    print("scores_test_raw:", scores_test_raw.shape)
    print("emb_test:", emb_test.shape)

    return {
        "meta_test": meta_test,
        "scores_test_raw": scores_test_raw,
        "emb_test": emb_test
    }