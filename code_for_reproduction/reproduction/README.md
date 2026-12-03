# Reproducing the paper experiments

Install the environment using the [main README](../README.md). Run every command below from the `code_for_reproduction/` root with its environment activated and the companion `paper_training_data/` available. The launcher creates a working copy in the data package, restoring losslessly compressed inputs to their original paths automatically. Unless a different workspace name is selected, inputs and outputs below refer to `paper_training_data/_workspaces/local/`.

The code package's `scripts/rl.py` is the initial baseline, identical to archived `trajectory/policies/trial_0000.py`. Optimized historical policies, controlled ablation variants and generalization policies are kept separately. Use the corresponding entrypoints to evaluate their saved checkpoints.

## 1. Historical optimization trajectory

`trajectory/policies/` contains 50 historical candidate policies. `trajectory/policy_index.json` records commit identifiers and SHA-256 hashes matching the historical optimization graph. The data package provides candidate configurations, results, training curves and five trial_0029 evaluation archives used for inference interventions. These contain unchanged historical policy weights and the recorded SB3 version; optimizer/training state has been omitted. The documented inference loader reads the retained policy weights directly. Original full-archive hashes remain historical provenance; current archive and policy-weight hashes are recorded in the data manifest.

Recompute trajectory statistics and figures without model-service calls or retraining:

```bash
python -B release_tools/run_with_data.py reproduction/trajectory/scripts/analyze_trials.py
```

Outputs include `reproduction/trajectory/analysis/tables.md`, JSON tables in `analysis/data/`, and figures in `analysis/figures/`. The analysis reads archived commit descriptions and policy files and does not require the original Git history.

Retrain one historical candidate using its recorded budget and seed rules:

```bash
python -B release_tools/run_with_data.py reproduction/train_trajectory_policy.py \
  --trial trial_0029 --seed 0 --output reproduction/new_runs/trial0029_seed0
```

The entrypoint verifies the policy hash before training. Training seeds are 0–4. Add `--smoke --episodes 1` for a 64-step functional check; smoke results are explicitly recorded as such and do not replace full-budget training results. Choose a new output directory for each run.

## 2. Ablation and inference interventions

`ablation/sources/variants/` contains 19 actual variant implementations. `ablation/configs/` records protocols, seeds, budgets and frozen identities. The compact data package provides all 190 per-model training/evaluation records under `results/train/`, plus 20 inference-intervention jobs under `results/inference/`. It includes the selected D1 seed-0 ablation checkpoint; the other 189 selected ablation checkpoints are omitted for size. All 19 variant implementations, seed rules, training protocols and recorded episode results are retained, so statistical reconstruction still covers the complete matrix. Historical environment versions are in `ablation/requirements-portable.txt`.

Check variant contracts and reconstruct statistics:

```bash
python -B release_tools/run_with_data.py reproduction/ablation/verify_variants.py
python -B release_tools/run_with_data.py reproduction/ablation/analysis/generate_paper_analysis.py
```

The analysis checks frozen source/protocol hashes and reconstructs paired effects, confidence intervals, Holm-adjusted tests, tables and figures. Historical parameter-registration and feature-indexing behavior is retained. Main outputs are:

| Workspace path | Contents |
| --- | --- |
| `reproduction/ablation/analysis/paper_training_summary.csv` | Model-level training results |
| `reproduction/ablation/analysis/training_paired_effects.csv` | Predefined paired training contrasts |
| `reproduction/ablation/analysis/paper_inference_summary.csv` | Saved-policy inference summaries |
| `reproduction/ablation/analysis/source_pair_audit.md` | Key source comparisons |
| `reproduction/ablation/ANALYSIS_REPORT.md` | English interpretation and statistical limits |
| `reproduction/ablation/PAPER_RESULTS_AND_CAPTIONS.md` | English results text and figure captions |
| `reproduction/ablation/figures/paper_analysis/` | PNG, PDF and SVG figures |

Additional reports can be regenerated separately:

```bash
python -B release_tools/run_with_data.py reproduction/ablation/summarize.py
python -B release_tools/run_with_data.py reproduction/ablation/analyze_inference.py
```

These create `RESULTS.md` and `INFERENCE_FINDINGS.md`, respectively, under the workspace's `reproduction/ablation/`. `summarize.py` includes completed jobs only and updates the working copy of `analysis/summary.json`; keep a separate named workspace if comparing alternative derived summaries. Archived inputs in the data package remain unchanged.

Evaluate the included D1 seed-0 checkpoint on all 100 original test seeds:

```bash
python -B release_tools/run_with_data.py reproduction/evaluate_ablation.py \
  --variant D1 --seed 0 --episodes 100 \
  --output reproduction/new_runs/D1_seed0_evaluation.json
```

Use `--episodes 1` for a short check. New evaluations require a new output filename and do not overwrite archived results. The saved-checkpoint entrypoint supports the included checkpoint; other variant/seed combinations must first be trained in a new experiment directory.

Create a new experiment directory before retraining:

```bash
python -B release_tools/run_with_data.py reproduction/prepare_ablation_run.py ablation_repeat
python -B release_tools/run_with_data.py reproduction/new_runs/ablation_repeat/experiment.py train --variant D1 --seed 0
```

The full training matrix uses the registry's 19 actual variants and seeds 0–9. New runs record their own runner identity and remain distinguishable from historical training. Full-budget retraining can take substantially longer than the interface check.

## 3. Multi-seed generalization

`generalization_fusion_multiseed_v1/` provides policies and experiment code. The data package provides scenarios, protocols, models for five training seeds, 50 policy-evaluation jobs and 20 baseline-evaluation jobs, totaling 7,000 episode records.

```bash
python -B release_tools/run_with_data.py reproduction/generalization_fusion_multiseed_v1/run_multiseed.py contracts
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/analyze_results.py
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/compute_terminal_outcomes.py
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/plot_figures.py
```

The statistical script reproduces the original bootstrap draw order, checks saved intervals and writes `reproduction/generalization_paper_section_v1/data/statistics.json` and CSV tables. `compute_terminal_outcomes.py` recomputes the three-category terminal survivor outcomes (Manuscript Table 8) directly from raw episode logs and writes `terminal_outcomes_table8.{json,csv}`. Plots are written under that experiment's `figures/` directory. Available fallback fonts are used when the original font is missing.

Use a new directory for retraining and evaluation:

```bash
python -B release_tools/run_with_data.py reproduction/prepare_generalization_run.py generalization_repeat
python -B release_tools/run_with_data.py reproduction/new_runs/generalization_repeat/run_multiseed.py train --all
python -B release_tools/run_with_data.py reproduction/new_runs/generalization_repeat/run_multiseed.py evaluate --all
python -B release_tools/run_with_data.py reproduction/new_runs/generalization_repeat/run_multiseed.py baselines
python -B release_tools/run_with_data.py reproduction/new_runs/generalization_repeat/run_multiseed.py aggregate
```

## 4. Manuscript figures

Reproduce all quantitative manuscript figures (Figs. 4, 5, 7, 8, 9, 10 and 11) offline without Chrome:

```bash
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_data_figures_v3.py
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_fig8_legend_v5.py
```

These scripts read archived manuscript figure inputs and write PNGs under `reproduction/paper/figures/`. They do not automatically replace their archived inputs with new outputs of the other analysis scripts.

Reproduce schematic figures (Figs. 1–3, Fig. 6 and Graphical Abstract; requires Google Chrome on macOS, or Node.js + `sharp` for Fig. 6):

```bash
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_schematics_v2.py fig1 fig2 fig3
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_trial_0029_figure1_v5.py
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_graphical_abstract.py
```

## 5. Inputs, identities and new outputs

`trajectory/policy_index.json` records historical policy hashes. Experiment `configs/` directories record protocols, seeds and budgets. The companion data package's `DATA_MANIFEST.json` records archived file hashes, checked when a workspace is created.

All new results are written into the working copy. To use a separate workspace, add `--workspace-name review2` before the target script in every related command. Refer to the [main README](../README.md#7-files-and-output-locations) for custom data locations, workspace naming and output-path examples.
