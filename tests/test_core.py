import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from src.evaluation.metrics import ece, fit_threshold, selective, softmax  # noqa: E402
from src.evaluation.option_sets import restrict, sample_option_sets  # noqa: E402
from src.jev.bpdl import BPDL, BPDLConfig, predict_full, train_bpdl  # noqa: E402
from src.models.llm_baselines import parse_generation  # noqa: E402


def test_option_sets_contain_gold_and_are_deterministic():
    y = np.array([0, 5, -1, 9, 3])
    a = sample_option_sets(y, 10, 4)
    b = sample_option_sets(y, 10, 4)
    assert (a == b).all()
    for i, g in enumerate(y):
        assert len(set(a[i])) == 4
        if g >= 0:
            assert g in a[i]
    assert sample_option_sets(y, 10, 50).shape[1] == 10  # K capped at N


def test_hard_regime_uses_most_similar():
    sim = np.eye(5)
    sim[0, 3] = sim[3, 0] = 0.9
    s = sample_option_sets(np.array([0]), 5, 2, "hard", sim)
    assert set(s[0]) == {0, 3}


def test_metrics():
    conf = np.array([1.0, 1.0, 0.0, 0.0])
    corr = np.array([True, True, False, False])
    assert ece(conf, corr) == 0.0
    rng = np.random.default_rng(0)
    c = rng.random(1000)
    k = rng.random(1000) < c
    tau = fit_threshold(c, k, 0.1)
    assert selective(c, k, tau)["risk"] <= 0.1 + 1e-9


def test_bpdl_set_invariance_and_choice_floor():
    """Prop. 1: pair scores do not depend on the rest of the option set; Choice conf >= 1/K and
    never increases when a distractor is added; Noul prob of a fixed option is unchanged."""
    torch.manual_seed(0)
    m = BPDL(16, 6, BPDLConfig(d=8, hidden=16, scorer_hidden=8)).eval()
    X = np.random.default_rng(0).normal(size=(3, 16)).astype(np.float32)
    L = np.random.default_rng(1).normal(size=(6, 16)).astype(np.float32)
    S, T = predict_full(m, X, L)
    S3, T3 = predict_full(m, X, L[[1, 3, 5]])
    assert np.allclose(S[:, [1, 3, 5]], S3, atol=1e-5) and np.allclose(T[:, [1, 3, 5]], T3, atol=1e-5)
    for K in range(2, 7):
        p = softmax(S[:, :K]).max(1)
        assert (p >= 1.0 / K - 1e-6).all()
    p_small = softmax(S[:, :2])[:, 0]
    p_big = softmax(S[:, :3])[:, 0]
    assert (p_big <= p_small + 1e-7).all()


def test_bpdl_learns_toy_problem():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(5, 12)).astype(np.float32)
    y = rng.integers(0, 5, 400)
    X = (L[y] + 0.3 * rng.normal(size=(400, 12))).astype(np.float32)
    cfg = BPDLConfig(d=16, hidden=32, scorer_hidden=16, max_epochs=15, batch=32, patience=15)
    m, h = train_bpdl(X[:300], y[:300], X[300:], y[300:], L, cfg, seed=0)
    assert h[-1]["val_acc_fullset"] > 0.8 or max(x["val_acc_fullset"] for x in h) > 0.8


def test_parse_generation():
    opts = ["check balance", "transfer", "balance"]
    assert parse_generation("- check balance", opts) == 0
    assert parse_generation("transfer", opts) == 1
    assert parse_generation("none", opts) == -2
    assert parse_generation("I think the weather", opts) == -3


def test_restrict():
    S = np.arange(12).reshape(2, 6).astype(float)
    sets = np.array([[5, 0], [1, 2]])
    assert (restrict(S, sets) == np.array([[5, 0], [7, 8]])).all()


def test_ltt_threshold_controls_risk():
    """Learn-then-Test threshold: on exchangeable data the realised risk stays below eps."""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp13_remedies import ltt_threshold

    rng = np.random.default_rng(0)
    viol = 0
    for rep in range(20):
        conf = rng.uniform(size=6000)
        correct = rng.uniform(size=6000) < 0.7 + 0.3 * conf  # error rate falls with confidence
        cal, test = slice(0, 3000), slice(3000, 6000)
        tau = ltt_threshold(conf[cal], correct[cal], eps=0.05, delta=0.1)
        acc = conf[test] >= tau
        viol += acc.any() and (~correct[test][acc]).mean() > 0.05
    assert viol <= 4  # delta = 0.1 allows about 2 of 20; generous bound for test-set noise
