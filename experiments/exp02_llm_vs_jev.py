"""Experiment 2: bounded parallel decision vs open-ended generation, with the SAME backbone.

Items: 200 test items per dataset drawn with a fixed seed (CLINC150: from the prior-matched pool,
so it includes OOS items at the validation proportion). Option sets are identical to the ones
used in exp07 (same sampler, same seed). For every item and K we run:
  gen   - open-ended generation with the K options listed in the prompt ('none' allowed)
  lik   - option-likelihood Choice (one batched forward pass over K continuations)
  noulq - prompted Noul (P(yes) for every option, one batched forward pass)
Per-item outputs go to results/llm_items_<dataset>.csv. Wall-clock latencies from this script
are NOT used in the paper when other jobs share the CPU; exp06_efficiency.py re-measures latency
in isolation.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data  # noqa: E402
from exp07_kscaling import K_GRIDS, matched_mask  # noqa: E402

from src.evaluation.kscaling import option_sets  # noqa: E402
from src.models.llm_baselines import generate_decision, likelihood_decision, noul_prompt_decision  # noqa: E402
from src.preprocessing.text import humanize_label  # noqa: E402
from src.utils import RESULTS, get_logger  # noqa: E402

N_ITEMS = 200
ITEM_SEED = 7


def item_subset(y, n, seed=ITEM_SEED):
    pool = np.arange(len(y))
    if (y < 0).any():
        yv_frac = 100 / 3100  # CLINC150 validation OOS proportion (see exp07)
        n_keep = int(round(yv_frac / (1 - yv_frac) * (y >= 0).sum()))
        pool = np.where(matched_mask(y, n_keep))[0]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--datasets", default="clinc150,banking77")
    ap.add_argument("--methods", default="gen,lik,noulq")
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    log = get_logger("exp02")
    n_items = 20 if a.quick else N_ITEMS
    for d in a.datasets.split(","):
        ds, _, _ = get_data(d)
        y = ds["splits"]["test"]["y"]
        texts = ds["splits"]["test"]["text"]
        N = len(ds["labels"])
        opt_text = [humanize_label(l) for l in ds["labels"]]
        items = item_subset(y, n_items)
        grid = K_GRIDS[d] if not a.quick else [2, 8]
        q = "_quick" if a.quick else ""
        out_p = RESULTS / f"llm_items_{d}{q}.csv"
        done = set()
        rows = []
        if out_p.exists():
            prev = pd.read_csv(out_p)
            rows = prev.to_dict("records")
            done = {(r["method"], r["K"], r["item"]) for r in rows}
        for K in grid:
            sets_all = option_sets(f"{d}_test_random", y, N, min(K, N), "random")
            for meth in a.methods.split(","):
                t_start = time.time()
                for i in items:
                    if (meth, min(K, N), int(i)) in done:
                        continue
                    opts_idx = sets_all[i]
                    opts = [opt_text[j] for j in opts_idx]
                    base = {"dataset": d, "method": meth, "K": min(K, N), "item": int(i), "gold": int(y[i])}
                    if meth == "gen":
                        r = generate_decision(texts[i], opts)
                        pp = r["pred_pos"]
                        pred = int(opts_idx[pp]) if pp >= 0 else pp
                        rows.append({**base, "pred": pred, "conf": r["conf"], "latency_s": r["latency_s"],
                                     "prompt_tokens": r["prompt_tokens"], "gen_tokens": r["gen_tokens"],
                                     "forward_passes": r["forward_passes"], "raw_output": r["text"][:80]})
                    elif meth == "lik":
                        r = likelihood_decision(texts[i], opts)
                        s = r["scores"]
                        p = np.exp(s - s.max())
                        p /= p.sum()
                        rows.append({**base, "pred": int(opts_idx[s.argmax()]), "conf": float(p.max()),
                                     "latency_s": r["latency_s"], "prompt_tokens": r["tokens_processed"],
                                     "gen_tokens": 0, "forward_passes": r["forward_passes"]})
                    elif meth == "noulq":
                        r = noul_prompt_decision(texts[i], opts)
                        qv = r["q"]
                        rows.append({**base, "pred": int(opts_idx[qv.argmax()]), "conf": float(qv.max()),
                                     "latency_s": r["latency_s"], "prompt_tokens": r["prompt_tokens"],
                                     "gen_tokens": 0, "forward_passes": r["forward_passes"]})
                pd.DataFrame(rows).to_csv(out_p, index=False)
                log.info(f"{d} K={K} {meth} done in {time.time()-t_start:.1f}s")
