"""Reproduce the revised analysis (calibration-split protocol) reported in the main text of the revised manuscript.

  python run_revision.py                 # full: featurise, retrain all models, run every revised analysis
  python run_revision.py --skip_train    # analyses only, from saved score bundles (results/scores/*_v2.npz)

Protocol: the validation split is divided once (stratified, seed 13) into half A (early stopping, hyperparameters,
calibrators, Learn-then-Test candidate thresholds) and half B (threshold fitting only). The test split is used only
for evaluation. Analyses marked "original protocol" in the supplement are reproduced by run_all.py.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
DATASETS = "clinc150,banking77,hwu64,metatool"


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"<<< done in {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_download", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    if not a.skip_train:
        if not a.skip_download:
            run([PY, "scripts/download_data.py"])
        run([PY, "-m", "pytest", "-q", "tests"])
        run([PY, "scripts/featurize_all.py", "smollm2", "banking77", "hwu64", "metatool", "clinc150"])
        run([PY, "experiments/exp01_train_all.py", "--calsplit", "--datasets", DATASETS, "--variants", "bpdl",
             "--seeds", "11,22,33,44,55"])
    for script, extra in [
        ("experiments/exp_v2_core.py", []),            # all signals x rules x K x pools, counts + bootstrap draws
        ("experiments/analysis_v2.py", []),            # confirmatory tests (seed level), CIs, risk control, cost, human side
        ("experiments/exp17_controls.py", ["--calsplit"]),
        ("experiments/controls_v2_report.py", []),
        ("experiments/channels_ece_v2.py", []),
        ("experiments/supp_v2_extra.py", []),
        ("experiments/tables_v2.py", []),
        ("experiments/figures_v2.py", []),
        ("experiments/fig_v2_procedure.py", []),
    ]:
        run([PY, script, *extra])


if __name__ == "__main__":
    main()
