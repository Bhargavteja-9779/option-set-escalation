# When the Option Set Changes — code and results

Code, protocol file and result files for the manuscript

> *When the Option Set Changes: Confidence-Based Escalation to Human Reviewers in Decision Layers with Runtime Option Sets*
> (revised version, under review at *Computers in Human Behavior Reports*).

It contains:

- **BPDL**, an open decision layer in the style of the Jev interface. It works on a frozen SmolLM2-135M language model and returns two kinds of confidence for options supplied as text at request time:
  - **Choice**, a softmax over the offered options;
  - **Noul**, an independent per-option sigmoid.
- the conventional baselines;
- every experiment and analysis in the paper and its supplement.

> **Scope.** TypeSafe AI's proprietary Jev model was **not** evaluated, because its weights and API were not accessible to us. "Jev-style" refers to the interface only: bounded decisions over caller-defined options, with probabilities.

## 1. Install

```bash
pip install -r requirements.txt          # or: conda env create -f environment.yml
```

The revised analyses were run with Python 3.13 and PyTorch 2.15 (CPU); the original analyses with Python 3.11 and PyTorch 2.14. Both work. No GPU is needed.

## 2. Data and backbone (all public)

```bash
python scripts/download_data.py          # downloads and checksum-verifies all datasets and the backbone
```

| Asset | Source | Licence |
|---|---|---|
| CLINC150 | `clinc/oos-eval`, `data_full.json` | CC BY 3.0 |
| BANKING77 | `PolyAI-LDN/task-specific-datasets` | CC BY 4.0 |
| HWU64 | `xliuhw/NLU-Evaluation-Data`, `AnnotatedData` | CC BY 4.0 |
| MetaTool ToolE | `HowieHwong/MetaTool` | MIT |
| SmolLM2-135M-Instruct, Q4_1 GGUF | PyPI `llm-smollm2==0.1.2` (SHA-256 verified) | Apache-2.0 |

The datasets are not redistributed here. The splits are deterministic (`src/data/datasets.py`).

## 3. Reproduce

**Revised analysis (main text of the revised manuscript):**

```bash
python run_revision.py                   # featurise, retrain all models, run all revised analyses
python run_revision.py --skip_train      # analyses only, from saved score bundles
```

Revised protocol. The validation split is divided once into halves A and B (stratified, seed 13):
- half A is used for early stopping, hyperparameters, calibrators and Learn-then-Test candidate thresholds;
- half B is used only to fit thresholds;
- the test split is used only for evaluation.

Run time on 2 CPU cores: about 40 min to featurise and a few hours to retrain. The analyses take under 30 min.

**Original analysis** (supplementary sections marked "original protocol"):

```bash
python run_all.py --mode full
```

### Script map (revised analysis)

| Step | Script | Output |
|---|---|---|
| Training under the revised protocol | `experiments/exp01_train_all.py --calsplit` | `results/scores/*_v2.npz` |
| All signals × rules × K × test pools | `experiments/exp_v2_core.py` | `results/core_v2.csv`, `core_v2_boot.npz` |
| Confirmatory tests, CIs, risk control, cost, human-side quantities | `experiments/analysis_v2.py` | `tables/v2_*.csv`, `results/analysis_v2.json` |
| Control analyses | `experiments/exp17_controls.py --calsplit`, `controls_v2_report.py` | `results/controls_v2.csv`, Figure 3 |
| Three channels, ECE | `experiments/channels_ece_v2.py` | Figure 1, Table S16 |
| Supplementary analyses | `experiments/supp_v2_extra.py` | Tables S6, S14, S20, S21 |
| Manuscript tables and figures | `experiments/tables_v2.py`, `figures_v2.py`, `fig_v2_procedure.py` | `tables/ms_v2_*.csv`, `figures/fig_v2_*.png` |
| Numbers quoted in the paper | — | `results/analysis_v2.json` (written by the scripts above) |

## 4. Protocol file and deviations

`config/preregistration.yaml` records the hypotheses, seeds, metrics and protocol. It was written on 28 September 2026, before the main experiments, and kept in this repository.

It was **not** lodged with an independent registry, so its timing cannot be verified independently. For that reason the paper calls it a *pre-specified protocol*, not a pre-registration.

Every deviation from it is listed in `DEVIATIONS.md` and in Table 2 of the paper.

## 5. Layout

```
src/data            dataset loaders and deterministic splits (incl. the revised calibration split)
src/preprocessing   normalisation, label humanisation, duplicate audit
src/models          frozen backbones, discriminative baselines, LLM decoding baselines
src/jev             BPDL (Choice + Noul heads, episodic K-randomised training), calibration maps
src/evaluation      option-set sampler, metrics, threshold-transfer evaluation
src/statistics      bootstrap, McNemar, Wilcoxon, Holm, CIs
experiments/        one script per experiment and analysis
scripts/            data download, featurisation, manuscript assembly
tests/              unit tests (set invariance, sampler, metrics, parser, toy learning)
results/ tables/    result files of both protocols (per-item score bundles are released separately because of their size)
```

## 6. Citation

If you use this code, please cite the paper (citation to be added on publication).

## Licence

MIT (code). The datasets keep their own licences (see above).
