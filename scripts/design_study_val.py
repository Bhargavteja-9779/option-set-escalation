"""Validation-only design study for BPDL training length / K-distribution (seed 999, which is NOT
one of the five evaluation seeds). Only validation accuracy at the full option set is inspected.
Result is recorded in results/design_study_val.json and in DEVIATIONS.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from common import get_data  # noqa: E402
from src.jev.bpdl import BPDLConfig, train_bpdl  # noqa: E402
from src.utils import RESULTS, save_json, set_seed, get_logger  # noqa: E402

CONFIGS = {
    "A_prereg_30ep": {},
    "B_60ep_cosine": {"max_epochs": 60, "patience": 10, "cosine_lr": True},
    "C_60ep_cosine_pfull0.5": {"max_epochs": 60, "patience": 10, "cosine_lr": True, "p_full": 0.5},
}
if __name__ == "__main__":
    log = get_logger("design_study")
    ds, F, L = get_data("clinc150")
    out = {}
    for name, ov in CONFIGS.items():
        set_seed(999)
        m, h = train_bpdl(F["train"], ds["splits"]["train"]["y"], F["val"], ds["splits"]["val"]["y"], L,
                          BPDLConfig(**ov), 999, log)
        out[name] = {"best_val_acc": max(x["val_acc_fullset"] for x in h), "epochs_run": len(h), "cfg": ov}
        log.info(f"{name}: {out[name]}")
        save_json(out, RESULTS / "design_study_val.json")
