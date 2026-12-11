"""Experiment 1 (training part): fit all discriminative baselines and BPDL variants.

Writes score bundles to results/scores/. Evaluation happens in exp07_kscaling.py.
Usage: python experiments/exp01_train_all.py [--quick] [--variants bpdl,bpdl_fullset,...] [--datasets ...] [--seeds ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import BPDL_VARIANTS, run_baselines, run_bpdl  # noqa: E402

from src.utils import SEEDS, get_logger  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="clinc150,banking77,hwu64")
    ap.add_argument("--variants", default="bpdl")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--calsplit", action="store_true", help="revision protocol v2 (validation halves A/B)")
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    common.MODE["calsplit"] = a.calsplit
    log = get_logger("exp01")
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.quick:
        seeds = seeds[:1]
    for d in a.datasets.split(","):
        if not a.skip_baselines:
            run_baselines(d)
            log.info(f"baselines done {d}")
        for v in a.variants.split(","):
            if v == "bpdl_no_oos" and d != "clinc150":
                continue  # only CLINC150 has OOS training data
            assert v in BPDL_VARIANTS, v
            for s in seeds:
                run_bpdl(v, d, s)
                log.info(f"{v} {d} seed {s} done")
