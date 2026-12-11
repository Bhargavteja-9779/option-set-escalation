"""Experiment 6: computational cost as a function of decision-space size K (run in isolation).

Measured on the host CPU (no other experiment running), batch size 1 unless noted:
  encode      : backbone forward pass for one input (mean-pooled features)
  bpdl_head   : BPDL scoring of K options given the encoded input and cached option embeddings
  bpdl_total  : encode + bpdl_head (option embeddings are cached once per option set)
  bpdl_batch  : throughput of the BPDL head for 256 inputs x K options
  lik / noulq / gen : LLM decoding formulations (same backbone), from src/models/llm_baselines.py
Reported: median and IQR latency over the measured items, prompt/processed tokens, generated
tokens, forward passes, analytical FLOPs, parameter counts and peak resident memory.
FLOPs: backbone ~ 2 * P_nonembed * tokens (Kaplan et al. approximation; KV-cache decoding);
BPDL head: exact count of multiply-accumulates of its linear layers x 2.
Energy was not measurable on this virtual machine (no RAPL/powercap interface exposed).
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import get_data, load_bpdl_model  # noqa: E402
from exp02_llm_vs_jev import item_subset  # noqa: E402

from src.evaluation.kscaling import option_sets  # noqa: E402
from src.jev.bpdl import n_params  # noqa: E402
from src.models.backbone import load_lm, smollm_features  # noqa: E402
from src.models.llm_baselines import generate_decision, likelihood_decision, noul_prompt_decision  # noqa: E402
from src.preprocessing.text import humanize_label  # noqa: E402
from src.utils import RESULTS, get_logger, save_json  # noqa: E402


def bpdl_head_flops(cfg, D, K):
    d, H, Hs = cfg.d, cfg.hidden, cfg.scorer_hidden
    tower = D * H + H * d
    per_opt_pair = 2 * d * Hs + Hs * 2  # W_m(u*v), W_a(|u-v|), output layer
    per_input = tower + d * Hs  # x tower + W_u
    return 2 * (per_input + K * per_opt_pair)  # option tower + W_v amortised (cached)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n_items", type=int, default=30)
    a = ap.parse_args()
    common.MODE["quick"] = a.quick
    log = get_logger("exp06")
    torch.set_num_threads(torch.get_num_threads())
    d = "clinc150"
    ds, F, L = get_data(d)
    tok, lm = load_lm()
    P_total = sum(p.numel() for p in lm.parameters())
    P_embed = lm.model.embed_tokens.weight.numel()
    P_nonembed = P_total - P_embed
    y = ds["splits"]["test"]["y"]
    texts = ds["splits"]["test"]["text"]
    items = item_subset(y, 5 if a.quick else a.n_items, seed=8)
    N = len(ds["labels"])
    opt_text = [humanize_label(l) for l in ds["labels"]]
    model = load_bpdl_model(d, 11)
    Lt = torch.tensor(L)
    grid = [2, 8, 32, 150] if a.quick else [2, 4, 8, 16, 32, 64, 150]
    rows = []
    # warm-up
    smollm_features([texts[items[0]]], batch_size=1, use_cache=False)
    generate_decision(texts[items[0]], opt_text[:4])
    for K in grid:
        sets = option_sets(f"{d}_test_random", y, N, K, "random")
        for i in items:
            opts = [opt_text[j] for j in sets[i]]
            ntok = len(tok(texts[i])["input_ids"])
            t0 = time.perf_counter()
            x = smollm_features([texts[i]], batch_size=1, use_cache=False)
            t_enc = time.perf_counter() - t0
            with torch.no_grad():
                V = model.encode_options(Lt[sets[i]], None)  # cached per option set in deployment
                xs = torch.tensor(F["test"][i: i + 1])
                t0 = time.perf_counter()
                u = model.enc_x(xs)
                s_, t_ = model.pair_scores(u, V)
                _ = torch.softmax(s_, -1), torch.sigmoid(t_)
                t_head = time.perf_counter() - t0
            # uncached option encoding: the K option texts are new to the system and must be encoded
            t0 = time.perf_counter()
            smollm_features(opts, batch_size=32, use_cache=False)
            t_opt = time.perf_counter() - t0
            base = {"K": K, "item": int(i)}
            rows.append({**base, "method": "bpdl_uncached", "latency_s": t_enc + t_opt + t_head, "head_latency_s": t_head,
                         "encode_latency_s": t_enc + t_opt, "tokens": ntok + sum(len(tok(o)["input_ids"]) for o in opts),
                         "gen_tokens": 0, "forward_passes": 2,
                         "flops": 2 * P_nonembed * (ntok + sum(len(tok(o)["input_ids"]) for o in opts)) + bpdl_head_flops(model.cfg, F["test"].shape[1], K)})
            rows.append({**base, "method": "bpdl", "latency_s": t_enc + t_head, "head_latency_s": t_head,
                         "encode_latency_s": t_enc, "tokens": ntok, "gen_tokens": 0, "forward_passes": 1,
                         "flops": 2 * P_nonembed * ntok + bpdl_head_flops(model.cfg, F["test"].shape[1], K)})
            r = likelihood_decision(texts[i], opts)
            rows.append({**base, "method": "lik", "latency_s": r["latency_s"], "tokens": r["tokens_processed"],
                         "gen_tokens": 0, "forward_passes": r["forward_passes"], "flops": 2 * P_nonembed * r["tokens_processed"]})
            r = noul_prompt_decision(texts[i], opts)
            rows.append({**base, "method": "noulq", "latency_s": r["latency_s"], "tokens": r["prompt_tokens"],
                         "gen_tokens": 0, "forward_passes": r["forward_passes"], "flops": 2 * P_nonembed * r["prompt_tokens"]})
            r = generate_decision(texts[i], opts)
            rows.append({**base, "method": "gen", "latency_s": r["latency_s"], "tokens": r["prompt_tokens"],
                         "gen_tokens": r["gen_tokens"], "forward_passes": r["forward_passes"],
                         "flops": 2 * P_nonembed * (r["prompt_tokens"] + r["gen_tokens"])})
        log.info(f"K={K} done")
    df = pd.DataFrame(rows)
    q = "_quick" if a.quick else ""
    df.to_csv(RESULTS / f"efficiency_items{q}.csv", index=False)
    # batched BPDL head throughput
    thr = []
    with torch.no_grad():
        X = torch.tensor(F["test"][:256])
        for K in grid:
            V = model.encode_options(Lt[:K], None)
            t0 = time.perf_counter()
            for _ in range(3):
                u = model.enc_x(X)
                model.pair_scores(u, V)
            dt = (time.perf_counter() - t0) / 3
            thr.append({"K": K, "decisions_per_s_head_batch256": 256 / dt})
    X = ds["splits"]["test"]["text"][:256]
    t0 = time.perf_counter()
    smollm_features(X, batch_size=64, use_cache=False)
    enc_thr = 256 / (time.perf_counter() - t0)
    summary = {
        "backbone_params_total": P_total, "backbone_params_nonembedding": P_nonembed,
        "bpdl_head_params": n_params(model), "encode_throughput_batch64_per_s": enc_thr,
        "bpdl_head_throughput": thr, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "torch_threads": torch.get_num_threads(), "energy": "not measured (no powercap interface on this VM)",
    }
    save_json(summary, RESULTS / f"efficiency_summary{q}.json")
    log.info(str(summary))
