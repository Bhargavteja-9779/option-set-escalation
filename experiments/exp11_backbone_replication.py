"""Experiment 11: does the decision-space-shift finding depend on the backbone?

Replicates the CLINC150 threshold-transfer analysis with a completely different frozen
representation: mean-pooled 300-d static word vectors (spaCy en_core_web_md 3.7.1). BPDL (5 seeds)
and the LR head are trained on these features and evaluated with the exp07 protocol.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import bundle_path, get_data, run_bpdl, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, label_similarity, matched_mask  # noqa: E402

from src.evaluation.kscaling import evaluate_bundle  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.utils import RESULTS, get_logger, save_json  # noqa: E402

if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    q = "_quick" if common.MODE["quick"] else ""
    log = get_logger("exp11")
    d = "clinc150"
    ds, F, L = get_data(d, "spacy_md")
    y = {s: v["y"] for s, v in ds["splits"].items()}
    yv = y["val"]
    mask = matched_mask(y["test"], int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y["test"] >= 0).sum())))
    sim = label_similarity(L)
    rows = []
    for s in seeds_for("bpdl"):
        b = run_bpdl("bpdl", d, s, backbone="spacy_md", tag="_spacy")
        r, _ = evaluate_bundle(b, d, "bpdl", s, K_GRIDS[d], ("random",), sim, test_mask=mask,
                               extra={"backbone": "spacy_md", "pool": "matched"})
        rows += r
        log.info(f"bpdl spacy seed {s}")
    N = len(ds["labels"])
    S, meta = B.feat_lr(F["train"], y["train"], F["val"], yv, {"test": F["test"]}, N)
    b = {"S_val": S["val"], "y_val": yv, "S_test": S["test"], "y_test": y["test"]}
    np.savez_compressed(bundle_path("feat_lr", d, 0, "_spacy"), **b)
    save_json(meta, bundle_path("feat_lr", d, 0, "_spacy").with_suffix(".json"))
    r, _ = evaluate_bundle(b, d, "feat_lr", 0, K_GRIDS[d], ("random",), sim, test_mask=mask,
                           extra={"backbone": "spacy_md", "pool": "matched"})
    rows += r
    pd.DataFrame(rows).to_csv(RESULTS / f"backbone_replication{q}.csv", index=False)
