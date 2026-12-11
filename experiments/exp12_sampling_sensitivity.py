"""Experiment 12: sensitivity of the threshold-transfer results to the
random draw of option sets. exp07 uses one option-set sampling seed (12345) shared by all methods; here the
BPDL and LR-head analyses are repeated with three additional, fixed sampling seeds {1, 2, 3} (validation and test
option sets both resampled). Output: results/sampling_sensitivity.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bundle, seeds_for  # noqa: E402
from exp07_kscaling import K_GRIDS, label_similarity, matched_mask  # noqa: E402

import src.evaluation.kscaling as ks  # noqa: E402
from src.evaluation import option_sets as osm  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

if __name__ == "__main__":
    common.MODE["quick"] = "--quick" in sys.argv
    q = "_quick" if common.MODE["quick"] else ""
    log = get_logger("exp12")
    rows = []
    orig = osm.sample_option_sets
    for sseed in [1, 2, 3]:
        ks._SET_CACHE.clear()
        ks.sample_option_sets = lambda y, N, K, regime="random", label_sim=None, seed=None, _s=sseed: orig(y, N, K, regime, label_sim, seed=_s)
        for d in ["clinc150", "banking77", "hwu64", "metatool"]:
            ds, F, L = get_data(d)
            y = ds["splits"]["test"]["y"]
            pools = {"all": None}
            if (y < 0).any():
                yv = ds["splits"]["val"]["y"]
                pools = {"matched": matched_mask(y, int(round((yv < 0).mean() / (1 - (yv < 0).mean()) * (y >= 0).sum()))),
                         "oos_heavy": None}
            for m in ["bpdl", "feat_lr"]:
                for s in seeds_for(m):
                    b = load_bundle(m, d, s)
                    for pool, mask in pools.items():
                        r, _ = ks.evaluate_bundle(b, d, m, s, K_GRIDS[d], ("random",), None, eps_list=(0.05,),
                                                  test_mask=mask, extra={"pool": pool, "sampling_seed": sseed})
                        rows += [x for x in r if x["signal"] in ("choice_ts", "noul_platt", "maxlogit")]
            log.info(f"sampling seed {sseed} {d} done")
    pd.DataFrame(rows).to_csv(RESULTS / f"sampling_sensitivity{q}.csv", index=False)
