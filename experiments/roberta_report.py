"""Table and numbers for Experiment 16 (frozen RoBERTa-base backbone)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import RESULTS, TABLES  # noqa: E402
from src.visualization.plots import NICE  # noqa: E402

r = pd.read_csv(RESULTS / "backbone_roberta.csv")
r = r[r.eps == 0.05]
N = r.groupby("dataset").K.transform("max")
r["N"] = N
NUM, rows = {}, []


def put(k, v):
    NUM[k] = f"{v:.3f}" if isinstance(v, float) else str(v)


for d in ["clinc150", "banking77", "hwu64"]:
    for pool in (["matched", "oos_heavy"] if d == "clinc150" else ["all"]):
        for m in ["bpdl", "feat_lr"]:
            z = r[(r.dataset == d) & (r.pool == pool) & (r.method == m)]
            if z.empty:
                continue
            Nd = int(z.N.iloc[0])
            acc = z[(z.K == Nd) & (z.signal == "choice_ts") & (z.K_cal == Nd)].acc_in_scope.mean()
            row = {"dataset": NICE[d], "pool": pool, "method": NICE[m], "seeds": z.seed.nunique(), "accuracy (K = N)": f"{acc:.3f}"}
            put(f"rob_{d}_{pool}_{m}_acc", float(acc))
            for sig in ["choice_ts", "maxlogit", "noul_platt"]:
                a = z[(z.signal == sig) & (z.K == 2) & (z.K_cal == Nd)]
                u = z[(z.signal == sig) & (z.K == Nd) & (z.K_cal == 4)]
                if a.empty:
                    continue
                row[f"risk K=2 (τ@N), {sig}"] = f"{a.risk.mean():.3f}"
                row[f"coverage K=2 (τ@N), {sig}"] = f"{a.coverage.mean():.3f}"
                row[f"risk K=N (τ@4), {sig}"] = f"{u.risk.mean():.3f}"
                put(f"rob_{d}_{pool}_{m}_{sig}_risk2", float(a.risk.mean()))
                put(f"rob_{d}_{pool}_{m}_{sig}_cov2", float(a.coverage.mean()))
                put(f"rob_{d}_{pool}_{m}_{sig}_riskup", float(u.risk.mean()))
            rows.append(row)
pd.DataFrame(rows).to_csv(TABLES / "supp_S20_roberta.csv", index=False)
b = r[r.method == "bpdl"]
ups = [float(NUM[k]) for k in NUM if k.endswith("_riskup") and "_bpdl_" in k and "oos_heavy" not in k]
put("rob_riskup_min", min(ups)); put("rob_riskup_max", max(ups))
put("rob_nseeds_clinc", int(b[b.dataset == "clinc150"].seed.nunique()))
allnum = json.load(open(RESULTS / "manuscript_numbers.json"))
allnum.update(NUM)
json.dump(allnum, open(RESULTS / "manuscript_numbers.json", "w"), indent=1, sort_keys=True)
print(pd.DataFrame(rows).to_string())
