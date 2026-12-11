"""Decision-space-size (K) evaluation: accuracy, calibration and escalation-threshold transfer.

For a method bundle (S = Choice logits, T = Noul logits over the full label set) and an option set
of size K, the decision is k* = argmax over the set of the ranking score, and several acceptance
signals are evaluated:

  choice_msp  : max softmax(S_set)                          (T = 1)
  choice_ts   : max softmax(S_set / T_full)                  (single temperature fitted at full set)
  choice_kts  : max softmax(S_set / T(K))                    (K-aware temperature, see calibration.py)
  maxlogit    : S[k*]                                        (unnormalised, set-invariant; Hendrycks et al. 2022)
  energy      : logsumexp(S_set)                             (Liu et al. 2020; set-dependent)
  noul        : sigmoid(T[k*])                               (independent per-option probability)
  noul_platt  : sigmoid(a T[k*] + b)                         (Platt-scaled at full set)
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from src.evaluation.metrics import decision_metrics, fit_threshold, selective, sigmoid, softmax
from src.evaluation.option_sets import restrict, sample_option_sets
from src.jev.calibration import T_of_K, k_aware_temperature, platt, temperature_scaling

_SET_CACHE: dict = {}


def option_sets(key, y, N, K, regime, label_sim=None):
    k = (key, len(y), N, K, regime)
    if k not in _SET_CACHE:
        _SET_CACHE[k] = sample_option_sets(y, N, K, regime, label_sim)
    return _SET_CACHE[k]


def signals_for(bundle, S_set, T_set, sets, K, cal):
    """Return (pred_label (n,), dict signal -> conf (n,))."""
    rank = S_set if cal.get("rank") != "T" else T_set
    j = rank.argmax(1)
    pred = sets[np.arange(len(sets)), j]
    sig = {}
    if cal.get("has_choice", True):
        sig["choice_msp"] = softmax(S_set).max(1)
        sig["choice_ts"] = softmax(S_set, cal["T"]).max(1)
        sig["choice_kts"] = softmax(S_set, T_of_K(cal["kab"], K)).max(1)
        sig["maxlogit"] = S_set[np.arange(len(j)), j]
        sig["energy"] = logsumexp(S_set, axis=1)
    if T_set is not None:
        t = T_set[np.arange(len(j)), j]
        sig["noul"] = sigmoid(t)
        sig["noul_platt"] = sigmoid(cal["platt"][0] * t + cal["platt"][1])
    return pred, sig


def fit_calibrators(bundle, K_grid, rank="S", has_choice=True):
    """Fit T (full set), T(K) and Platt on the validation split."""
    S, y = bundle["S_val"], bundle["y_val"]
    cal = {"rank": rank, "has_choice": has_choice}
    if has_choice:
        cal["T"] = temperature_scaling(S, y)
        cal["kab"] = k_aware_temperature(S, y, K_grid)
    if "T_val" in bundle:
        Tv = bundle["T_val"]
        r = S if rank == "S" else Tv
        j = r.argmax(1)
        correct = (j == y) & (y >= 0)
        cal["platt"] = platt(Tv[np.arange(len(j)), j], correct)
    return cal


def evaluate_bundle(bundle, dname, method, seed, K_grid, regimes=("random",), label_sim=None,
                    eps_list=(0.05, 0.10), K_cals=None, test_mask=None, rank="S", has_choice=True, extra=None):
    """Long-format rows: per K x regime x signal -> metrics + threshold-transfer outcomes."""
    N = bundle["S_test"].shape[1]
    Kfull = N
    K_grid = sorted({min(k, N) for k in K_grid})
    K_cals = K_cals or [Kfull, 4]
    cal = fit_calibrators(bundle, K_grid, rank, has_choice)
    has_T = "T_val" in bundle
    # thresholds fitted on validation at each K_cal (random regime)
    taus = {}
    # Thresholds are fitted on the calibration split when one exists (revision protocol v2: the
    # calibration split is untouched by training, model selection and calibrator fitting).
    sp = "cal" if "S_cal" in bundle else "val"
    yv = bundle[f"y_{sp}"]
    for Kc in K_cals:
        sets = option_sets(f"{dname}_{sp}", yv, N, Kc, "random")
        Sset = restrict(bundle[f"S_{sp}"], sets)
        Tset = restrict(bundle[f"T_{sp}"], sets) if has_T else None
        pred, sig = signals_for(bundle, Sset, Tset, sets, Kc, cal)
        correct = (pred == yv) & (yv >= 0)
        for name, c in sig.items():
            for eps in eps_list:
                taus[(Kc, name, eps)] = fit_threshold(c, correct, eps)
    rows = []
    yt = bundle["y_test"]
    mask = np.ones(len(yt), bool) if test_mask is None else test_mask
    for regime in regimes:
        for K in K_grid:
            sets_all = option_sets(f"{dname}_test_{regime}", yt, N, K, regime, label_sim)
            sets = sets_all[mask]
            y = yt[mask]
            Sset = restrict(bundle["S_test"][mask], sets)
            Tset = restrict(bundle["T_test"][mask], sets) if has_T else None
            pred, sig = signals_for(bundle, Sset, Tset, sets, K, cal)
            correct = (pred == y) & (y >= 0)
            for name, c in sig.items():
                m = decision_metrics(pred, c, y) if name.startswith(("choice", "noul")) else \
                    {**decision_metrics(pred, np.clip(c, 0, 1), y), "ece": np.nan, "ece_in_scope": np.nan, "brier": np.nan}
                if not name.startswith(("choice", "noul")):
                    from src.evaluation.metrics import aurc, oos_auroc

                    m["aurc"] = aurc(c, correct)
                    m["oos_auroc"] = oos_auroc(c, y < 0)
                    m["mean_conf"] = float(np.mean(c))
                base = {"dataset": dname, "method": method, "seed": seed, "K": K, "regime": regime, "signal": name,
                        **(extra or {}), **m}
                for Kc in K_cals:
                    for eps in eps_list:
                        tau = taus[(Kc, name, eps)]
                        sel = selective(c, correct, tau)
                        rows.append({**base, "K_cal": Kc, "eps": eps, "tau": tau, **sel,
                                     "risk_violation": 0.0 if np.isnan(sel["risk"]) else max(0.0, sel["risk"] - eps)})
    return rows, cal
