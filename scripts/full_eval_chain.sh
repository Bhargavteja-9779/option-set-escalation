#!/bin/bash
# Runs after full_train_chain.sh; strictly sequential so latency measurements are not contaminated.
set -e
cd "$(dirname "$0")/.."
python3 experiments/exp07_kscaling.py
python3 experiments/exp08_gate.py
python3 experiments/exp02_llm_vs_jev.py
python3 experiments/exp04_robustness.py
python3 experiments/exp05_generalization.py
python3 experiments/exp11_backbone_replication.py
python3 experiments/exp06_efficiency.py
python3 experiments/exp09_error_analysis.py
python3 experiments/exp10_statistics.py
python3 experiments/make_figures.py
python3 experiments/make_tables.py
