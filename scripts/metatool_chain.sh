#!/bin/bash
# Fourth dataset: LLM-agent tool selection (MetaTool ToolE).
set -e
cd "$(dirname "$0")/.."
python3 scripts/featurize_all.py smollm2 metatool
python3 experiments/exp01_train_all.py --datasets metatool --variants bpdl
echo METATOOL_TRAIN_DONE
