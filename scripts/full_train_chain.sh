#!/bin/bash
# Full training chain (sequential). Order and seeds fixed before any test result was inspected.
set -e
cd "$(dirname "$0")/.."
# Baselines whose validation-selected hyper-parameter hit the grid boundary are re-fitted with the extended grid
rm -f ../results/scores/feat_lr__*s0.* ../results/scores/feat_ovr__*s0.* ../results/scores/knn__*s0.*
python3 experiments/exp01_train_all.py --datasets clinc150,banking77,hwu64 --variants bpdl
python3 experiments/exp01_train_all.py --datasets clinc150 --skip_baselines --seeds 11,22,33 --variants bpdl_no_noul,bpdl_no_choice,bpdl_no_oos,bpdl_dot,bpdl_learned,bpdl_fullset
