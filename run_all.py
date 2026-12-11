"""One-command reproduction.

  python run_all.py --mode quick   # ~15-30 min on 2 CPU cores: validates data, features, training,
                                   # evaluation, statistics, figures and tables on small subsets
  python run_all.py --mode full    # all experiments of the paper (~10-14 h on 2 CPU cores)

Every number in the manuscript is read from files written by these steps (results/, tables/, figures/).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"<<< done in {time.time()-t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--skip_download", action="store_true")
    a = ap.parse_args()
    q = ["--quick"] if a.mode == "quick" else []
    if not a.skip_download:
        run([PY, "scripts/download_data.py"])
    run([PY, "-m", "pytest", "-q", "tests"])
    if a.mode == "full":
        run([PY, "scripts/featurize_all.py", "smollm2"])
    # Exp 1/3: training (main models, baselines, ablations)
    run([PY, "experiments/exp01_train_all.py", *q, "--datasets", "clinc150,banking77,hwu64,metatool", "--variants", "bpdl"])
    run([PY, "experiments/exp01_train_all.py", *q, "--datasets", "clinc150", "--skip_baselines", "--seeds", "11,22,33", "--variants",
         "bpdl_fullset,bpdl_no_noul,bpdl_no_choice,bpdl_no_oos,bpdl_dot,bpdl_learned"])
    # Exp 1/3/7/8: K-scaling, calibration, threshold transfer
    run([PY, "experiments/exp07_kscaling.py", *q])
    # Exp 8b (post-hoc, exploratory): K-indexed Choice threshold + Noul guard
    run([PY, "experiments/exp08_gate.py", *q])
    # Exp 2: LLM generation vs bounded decision (same backbone)
    run([PY, "experiments/exp02_llm_vs_jev.py", *q])
    # Exp 4: robustness; Exp 5: generalisation
    run([PY, "experiments/exp04_robustness.py", *q])
    run([PY, "experiments/exp05_generalization.py", *q])
    # Exp 11: backbone replication (static word vectors)
    run([PY, "experiments/exp11_backbone_replication.py", *q])
    # Exp 6: efficiency (run last, in isolation)
    run([PY, "experiments/exp06_efficiency.py", *q])
    # Exp 12: option-set sampling sensitivity; Exp 13: risk-controlled and K-matched thresholds (revision)
    run([PY, "experiments/exp12_sampling_sensitivity.py", *q])
    run([PY, "experiments/exp13_remedies.py", *q])
    # Exp 14-17 (not pre-registered): open-intent OOS replication, cost-driven thresholds, RoBERTa backbone, controls
    run([PY, "experiments/exp14_open_intent.py", *q])
    if a.mode == "full":
        run([PY, "scripts/featurize_all.py", "roberta", "clinc150", "banking77", "hwu64"])
        for e in ["exp15_cost_rules.py", "exp16_backbone_roberta.py", "exp17_controls.py"]:
            run([PY, f"experiments/{e}"])
    # Exp 9/10: error analysis and statistics
    run([PY, "experiments/exp09_error_analysis.py", *q])
    run([PY, "experiments/exp10_statistics.py", *q])
    # figures and tables
    run([PY, "experiments/make_figures.py", *q])
    run([PY, "experiments/make_tables.py", *q])
    if a.mode == "full":  # manuscript tables and numbers (full mode only)
        for step in ["manuscript_tables.py", "supplementary_tables.py", "manuscript_numbers.py", "remedies_report.py",
                     "cost_model.py", "open_intent_report.py", "roberta_report.py", "controls_report.py"]:
            run([PY, f"experiments/{step}"])
    print("\nAll steps finished. See ../results, ../figures, ../tables.")


if __name__ == "__main__":
    main()
