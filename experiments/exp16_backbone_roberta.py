"""Experiment 16 (added in revision 4): third backbone -- a bidirectional encoder.

Frozen RoBERTa-base (125M; mean-pooled last layer; bundled in spaCy en_core_web_trf 3.7.3) replaces the
decoder LM. BPDL is retrained unchanged (BANKING77 and HWU64: 5 seeds; CLINC150: seed 11 only, for compute
reasons) together with the LR head, and evaluated with the exp07 threshold-transfer protocol.
Output: results/backbone_roberta.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import bundle_path, get_data, run_bpdl  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402

from src.evaluation.kscaling import evaluate_bundle  # noqa: E402
from src.models import baselines as B  # noqa: E402
from src.utils import RESULTS, SEEDS, get_logger, save_json  # noqa: E402

PLAN = [("banking77", SEEDS), ("hwu64", SEEDS), ("clinc150", SEEDS[:1])]

if __name__ == "__main__":
    log = get_logger("exp16")
    rows = []
    for d, seeds in PLAN:
        ds, F, L = get_data(d, "roberta")
        y = {s: v["y"] for s, v in ds["splits"].items()}
        pools = {"all": None}
        if (y["test"] < 0).any():
            yv = y["val"]
            pools = {"matched": matched_mask(y["test"], int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y["test"] >= 0).sum()))),
                     "oos_heavy": None}
        N = len(ds["labels"])
        p = bundle_path("feat_lr", d, 0, "_roberta")
        if not p.exists():
            S, meta = B.feat_lr(F["train"], y["train"], F["val"], y["val"], {"test": F["test"]}, N)
            np.savez_compressed(p, S_val=S["val"], y_val=y["val"], S_test=S["test"], y_test=y["test"])
            save_json(meta, p.with_suffix(".json"))
        blr = dict(np.load(p))
        for pool, mask in pools.items():
            r, _ = evaluate_bundle(blr, d, "feat_lr", 0, K_GRIDS[d], ("random",), None, eps_list=(0.05,), test_mask=mask,
                                   extra={"backbone": "roberta", "pool": pool})
            rows += r
        for s in seeds:
            b = run_bpdl("bpdl", d, s, backbone="roberta", tag="_roberta")
            for pool, mask in pools.items():
                r, _ = evaluate_bundle(b, d, "bpdl", s, K_GRIDS[d], ("random",), None, eps_list=(0.05,), test_mask=mask,
                                       extra={"backbone": "roberta", "pool": pool})
                rows += r
            log.info(f"{d} seed {s} done")
            pd.DataFrame(rows).to_csv(RESULTS / "backbone_roberta.csv", index=False)
    log.info("written")
