# Deviations from the pre-specified protocol (`config/preregistration.yaml`)

All deviations below were decided **before any test-set result of the affected method was inspected**. Validation data only.

1. **Pair-scorer width (compute).** The pair scorer's hidden width was set to 256 (`scorer_hidden`), and its first layer was written in factorised form. The factorisation is mathematically identical to a linear layer on `[u, v, u*v, |u-v|]`. Reason: with width 512, one epoch did not fit the CPU budget. Decided after timing only; no accuracy had been observed.

2. **Feature standardisation.** SmolLM2 hidden states contain "massive activation" dimensions (|x| up to 2.5e4). The first BPDL run did not learn (validation accuracy 0.4%, chance level). All frozen features are therefore z-scored with statistics from the training utterances only. This applies to every feature-based method.

3. **BPDL training length (validation-only design study).** The pre-registered 30 epochs left validation accuracy still rising. A design study was run with a separate design seed (999, not an evaluation seed), CLINC150 validation only; see `results/design_study_val.json`:
   - (A) pre-registered 30 epochs: val acc 0.878;
   - (B) 60 epochs + cosine LR, patience 10: 0.917;
   - (C) as B plus 50% full-set episodes: 0.924.

   **B was adopted.** C's +0.007 is within the seed-to-seed spread of the MLP head (0.923–0.931), and C doubles the training cost. It also mixes the full-set regime into the episodic condition that is being ablated. The same training length and schedule are used by every BPDL ablation variant.

4. **Baseline hyper-parameter grids extended.** In the first run, the LR head's selected C (0.1) and the kNN k (5) sat on the edge of their grids. Before any test evaluation, the grids were extended to C ∈ {0.01, 0.03, 0.1, 0.3, 1, 10} and k ∈ {3, 5, 10, 25}, and those baselines were re-fitted. This strengthens the baselines, not the proposed method.

5. **Ablation seeds.** Because of CPU time (the full-set ablation takes about 50 min per run), the six BPDL ablation variants use 3 of the 5 pre-registered seeds (11, 22, 33). Every ablation comparison uses the full model on the **same three seeds**. Main results use all five seeds.

6. **CLINC150 out-of-scope prior.**
   - The pre-registration did not anticipate a mismatch in OOS share: validation has 3.2% OOS and test has 18%.
   - To separate decision-space shift from label-prior shift, the primary CLINC150 test pool keeps all in-scope items plus a fixed random subset of OOS items at the validation proportion (149; seed 2024).
   - The full OOS-heavy test set is reported separately as a stress test.

7. **HWU64 label count.** After removing items flagged irrelevant and labels with fewer than 25 items, 65 intents remain, not 64. The dataset name is kept for recognisability.

8. **Post-hoc exploratory experiment (Exp. 8b, `exp08_gate.py`).** Not pre-registered. The pre-registered primary hypothesis H1 was **not supported** on the primary (prior-matched) CLINC150 pool. It was supported only on the OOS-heavy official test pool. We therefore formulated H6 (a K-indexed Choice threshold combined with a Noul guard) and fixed its design before running it; the design is in the script docstring.
   - During the first run, a bug let guard-rejected items be accepted whenever the fitted Choice threshold fell below the sentinel value. The design says guard-rejected items are never accepted, so the implementation was corrected to match it. The design itself was not changed.
   - The paper labels all Exp. 8b results as exploratory.

9. **Fourth dataset added (MetaTool ToolE; LLM-agent tool selection).** Added to test external validity beyond intent classification. It follows the identical protocol, with seeds, K grid up to N = 199 and thresholds as for the other datasets. For this dataset only, the TF-IDF baseline uses word n-grams with min_df = 2, because the full vocabulary with 199 classes exceeded the 8 GB memory limit (out-of-memory kill). This was decided before any MetaTool result was inspected.

10. **Risk-controlled thresholds (Exp. 13, `exp13_remedies.py`, `remedies_report.py`).** Not pre-registered. Added to test whether a distribution-free risk-control procedure would prevent the threshold-transfer failures. The experiment reuses the saved per-item scores; no model was retrained. Its settings (Learn-then-Test, Clopper–Pearson/binomial p-values, 100 candidate thresholds, Bonferroni, δ = 0.10, ε = 0.05) were fixed before it was run and were not changed afterwards.

11. **Further analyses after the main study (Exp. 14–17).** Not pre-registered. Open-intent OOS replication on BANKING77/HWU64 (known-intent ratios 0.75/0.50; one known-intent draw per seed), cost-minimising thresholds and an operational cost model, a third frozen backbone (RoBERTa-base from spaCy en_core_web_trf 3.7.3; CLINC150 with seed 11 only, for compute reasons), and three control experiments on the saved scores. Each design is in the script docstring and was fixed before the script was run. The Exp. 15 baselines with target ε = 1/ρ were added after the first cost results, so that cost-minimising thresholds are compared against the cost-consistent fixed target.

12. **Revised data protocol (December 2026, in response to journal peer review).** All models were retrained with validation half A (stratified 50/50 split of the validation set, seed 13) for early stopping, hyperparameters and calibrators, and half B reserved for threshold fitting only (`common.split_validation`, flag `--calsplit`). Learn-then-Test now uses fixed-sequence testing over candidates derived from half A; the Bonferroni version is kept as a sensitivity analysis. The confirmatory test is now seed-level (paired t-test over seeds, Holm). The main text of the revised manuscript reports only these results; analyses not rerun are labelled "original protocol" in the supplement.
