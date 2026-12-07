# Auditable Multi-Agent Autonomous Research for Reinforcement-Learning Policy Discovery in Urban Earthquake Rescue

[![Python 3.12](https://img.shields.io/badge/Python-3.12.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform macOS arm64](https://img.shields.io/badge/Platform-macOS%20arm64-000000?logo=apple&logoColor=white)](#platform-and-runtime-requirements)
[![Offline Reproducible](https://img.shields.io/badge/Offline%20Reproduction-Verified-009E73)](#quick-start-for-editors-and-reviewers)

Official code, verified experimental data, and manuscript figure reproduction repository for:

> **Auditable multi-agent autonomous research for reinforcement-learning policy discovery in urban earthquake rescue**
>
> Chen Wang<sup>1,2</sup>, Bo-Chi Duan<sup>1,2</sup>, Li-Jia Xu<sup>1,2</sup>, Tak-Ming Chan<sup>3</sup>, Ahmed Elghazouli<sup>4,5</sup>, Jia-Jun Jiang<sup>1,2</sup>, Han-Bo Zhang<sup>1,2</sup>, An-Xin Guo<sup>1,2,*</sup>, Hui Li<sup>1,2,*</sup>
>
> <sup>1</sup> Key Laboratory of Intelligent Monitoring and Early Warning for Transportation Infrastructure, Ministry of Industry and Information Technology, Harbin Institute of Technology, Harbin 150090, China
> <sup>2</sup> School of Civil Engineering, Harbin Institute of Technology, Harbin 150090, China
> <sup>3</sup> Department of Civil Engineering, The University of Hong Kong, Hong Kong, China
> <sup>4</sup> Department of Civil and Environmental Engineering, Imperial College London, London, UK
> <sup>5</sup> Department of Civil and Environmental Engineering, The Hong Kong Polytechnic University, Hong Kong, China
> <sup>*</sup> Corresponding authors: `guoanxin@hit.edu.cn` (A.-X. Guo), `lihui@hit.edu.cn` (H. Li)

---

## Overview

We present an auditable, six-agent autonomous research framework powered by large language models (LLMs) that iteratively diagnoses operational bottlenecks, formulates falsifiable hypotheses, edits masked Proximal Policy Optimization (PPO) dispatch code, verifies structural contracts, interprets evaluations, and curates graph-structured research memory—while deterministic program stages enforce candidate isolation, validation gates, multi-seed evaluation, and code-hash freezing under a locked 72-h OpenStreetMap urban earthquake-rescue simulator.

### Key Reported Results

| Benchmark / Study | Scope | Main Finding |
| --- | --- | --- |
| **Autonomous Policy Discovery** (Figs. 4–9) | 60 autonomous rounds (50 validated nodes incl. root, 11 failed rounds); 100 paired development episodes (5 seeds × 20 scenarios) | Best discovered policy (`trial_0029`) raises mean rescue rate from **29.92%** (`trial_0000`) to **48.51%** (+18.59 pp / +62.13% relative) and surpasses expert heuristic **H0** (**44.93%**, +3.58 pp). |
| **Controlled Component Ablation** (Fig. 10; Tables 4–6) | 19 policy variants × 10 seeds = 190 models; 100 independent test scenarios + 20 inference-intervention jobs | Direct attention-to-logit skip adds **+9.59 pp** and the revised training protocol (extended budget, learning-rate schedule, and checkpoint selection) adds **+4.37 pp**; clean distance-free retrained policies reach **47.87%** (`R2_counter`) and **47.22%** (`D0`) vs. **45.31%** (H0). |
| **Ten-Condition Cross-Scale Generalisation** (Fig. 11; Tables 7–8) | 10 operating conditions (T0–T9, up to 2× buildings, units, and survivors; 1,000 unique scenarios × 5 seeds = 5,000 hybrid episodes) | Set-equivariant variable-entity hybrid dispatcher achieves **49.86%** mean rescue rate at **1.28–2.77 ms** median step latency, outperforming original **H0** (**44.58%**) and calibrated **H1** (**48.38%**) in **10/10 conditions** (50/50 seed–condition cells positive), while reducing both deceased (**−0.342 pp**) and alive-unrescued (**−1.143 pp**) fractions. |

---

## Repository Structure

```text
.
├── README.md                  # This guide (overview, figure/table traceability, and reproduction commands)
├── .gitignore                 # Excludes local credentials (.env), virtual environments, and generated workspaces
├── manuscript_figures/        # All 11 final manuscript figures (Figs. 1–11) + Graphical Abstract (PNG)
├── manuscript_data/           # 24 lightweight, human-readable JSON/CSV/JSONL source datasets (~2.1 MB)
│   ├── paper_data/            # Optimization trajectory, winning lineage, paired comparisons, and diagnostics
│   ├── ablation_analysis/     # 19-variant × 10-seed ablation summaries, paired effects, and inference phase
│   ├── generalization/        # 10-condition statistics, per-condition metrics, and Table 8 terminal outcomes
│   ├── agent_logs/            # Recorded optimization graph, SOTA node, heuristic baseline, and failed rounds
│   └── round_0029_trace/      # Audit trace and diff summary for the best discovered candidate (trial_0029)
├── code_for_reproduction/     # Full executable codebase, simulator wheel, 6-agent workflow, analysis & tests
│   ├── README.md              # Detailed code package guide and complete file reference
│   ├── PACKAGE_LAYOUT.json    # Expected data-package layout and DATA_MANIFEST SHA-256 verification digest
│   ├── .env.example           # Empty configuration template for optional online LLM research runs
│   ├── agent/                 # Six-role LLM autonomous research orchestrator and subagents
│   ├── scripts/               # Initial unoptimized masked-PPO baseline (trial_0000), simulator wrapper, H0
│   ├── reproduction/          # All 50 historical policies, ablation variants, generalization code & figure scripts
│   ├── release_tools/         # Integrity-checked workspace launcher (run_with_data.py)
│   ├── tests/                 # Interface checks and regression test suite
│   └── wheels/                # Prebuilt rescue_core simulator wheel (macOS arm64, CPython 3.12)
└── paper_training_data/       # Compact, SHA-256-verified raw archive (1,146 XZ-compressed inputs, ~48 MB)
    ├── README.md              # Detailed data package guide and 1,146-file inventory
    ├── DATA_MANIFEST.json     # Original and compressed byte sizes and SHA-256 hashes for all 1,146 inputs
    ├── cache/                 # Fixed 2 km × 2 km OpenStreetMap urban earthquake scenario
    └── reproduction/          # Raw per-episode logs, training curves, and archived model checkpoints
```

> **Quick inspection without installation:** Editors and reviewers can immediately inspect every publication figure in [`manuscript_figures/`](manuscript_figures/) and every derived dataset underlying all quantitative figures and tables in [`manuscript_data/`](manuscript_data/) directly in the GitHub web interface. No decompression or Python setup is needed to inspect these files.

---

## Manuscript Figure and Table Reproduction Map

### Figures (Figs. 1–11 and Graphical Abstract)

| Manuscript Figure | Ready-to-View File (`manuscript_figures/`) | Primary Source Data (`manuscript_data/`) | Reproduction Script (`code_for_reproduction/`) |
| --- | --- | --- | --- |
| **Fig. 1** — Urban earthquake-rescue environment | [`Fig01_environment.png`](manuscript_figures/Fig01_environment.png) | Simulator snapshot (`cache/hit_first_campus_2km_osm_scenario.json` in `paper_training_data/`) | `reproduction/paper/scripts/render_schematics_v2.py fig1`<sup>†</sup> |
| **Fig. 2** — Multi-agent autonomous research system | [`Fig02_system_framework.png`](manuscript_figures/Fig02_system_framework.png) | `agent_logs/optimization_graph.json`, `agent_logs/failed_rounds.jsonl`, `round_0029_trace/*` | `reproduction/paper/scripts/render_schematics_v2.py fig2`<sup>†</sup> |
| **Fig. 3** — Collaboration of the autonomous research roles | [`Fig03_multiagent_workflow.png`](manuscript_figures/Fig03_multiagent_workflow.png) | System workflow specification (`agent/`) | `reproduction/paper/scripts/render_schematics_v2.py fig3`<sup>†</sup> |
| **Fig. 4** — Recorded autonomous optimisation trajectory | [`Fig04_optimization_trajectory.png`](manuscript_figures/Fig04_optimization_trajectory.png) | `paper_data/all_trials.json`, `winning_lineage.json`, `failed_rounds.json` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 5** — Sequential rescue-rate gains along `trial_0029` ancestry | [`Fig05_winning_lineage_gains.png`](manuscript_figures/Fig05_winning_lineage_gains.png) | `paper_data/winning_lineage.json` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 6** — Optimised RL dispatch policy (`trial_0029`) | [`Fig06_trial_0029_architecture.png`](manuscript_figures/Fig06_trial_0029_architecture.png) | Frozen policy source (`reproduction/trajectory/policies/trial_0029.py`) | `reproduction/paper/scripts/render_trial_0029_figure1_v5.py`<sup>†</sup> |
| **Fig. 7** — Rescue-rate comparison on 100 paired development scenarios | [`Fig07_performance_comparison.png`](manuscript_figures/Fig07_performance_comparison.png) | `paper_data/paired_episode_results.json` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 8** — Paired rescue-rate gains across five seed/scenario groups | [`Fig08_paired_group_gains.png`](manuscript_figures/Fig08_paired_group_gains.png) | `paper_data/paired_statistics.json` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 9** — Behavioural diagnostics (`trial_0000` vs. `trial_0029`) | [`Fig09_mechanism_comparison.png`](manuscript_figures/Fig09_mechanism_comparison.png) | `paper_data/diagnostics.json`, `mechanism_comparison.json` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 10** — Controlled training ablation (19 variants × 10 seeds) | [`Fig10_controlled_ablation.png`](manuscript_figures/Fig10_controlled_ablation.png) | `ablation_analysis/training_variant_overview.csv`, `training_paired_effects.csv`, `paper_heuristic_summary.csv` | `reproduction/paper/scripts/render_data_figures_v3.py` |
| **Fig. 11** — Consistency across training seeds and 10 generalisation conditions | [`Fig11_generalization_stability.png`](manuscript_figures/Fig11_generalization_stability.png) | `generalization/statistics.json`, `generalization/per_condition.csv` | `reproduction/paper/scripts/render_fig8_legend_v5.py` |
| **Graphical Abstract** | [`Graphical_Abstract.png`](manuscript_figures/Graphical_Abstract.png) | Summary schematic of multi-agent policy design, 60-round autonomous discovery, and hybrid dispatch | `reproduction/paper/scripts/render_graphical_abstract.py`<sup>†</sup> |

<sup>†</sup> Schematic renderers export SVG and editable PPTX directly and rasterize high-DPI PNGs via headless Google Chrome (or Node.js + `sharp` for Fig. 6 when `NC_NODE_RUNTIME` and `NC_NODE_PACKAGES` are configured). All quantitative data figures (Figs. 4, 5, 7, 8, 9, 10, and 11) render offline using Matplotlib only.

### Tables (Tables 1–8)

| Manuscript Table | Content | Source Data (`manuscript_data/`) | Statistical Reconstruction Script (`code_for_reproduction/`) |
| --- | --- | --- | --- |
| **Table 1** | Comparison of representative LLM-based scheduling & autonomous research frameworks | Literature synthesis (conceptual) | — |
| **Table 2** | Heterogeneous rescue unit specifications and operational parameters | Simulator configuration (`scripts/quake_rescue_env.py`) | — |
| **Table 3** | Role-differentiated candidate scoring rules of expert heuristic H0 | Heuristic implementation (`scripts/heuristic.py`) | — |
| **Table 4** | Three-category terminal survivor outcomes on 100 independent test scenarios | `ablation_analysis/inference_phase.json` | `reproduction/ablation/analysis/generate_paper_analysis.py` |
| **Table 5** | Secondary operational indicators and inference-time module interventions | `ablation_analysis/inference_phase.json` | `reproduction/ablation/analysis/generate_paper_analysis.py` |
| **Table 6** | 19 ablation variants and 16 predefined paired contrasts (10 seeds each) | `ablation_analysis/training_variant_overview.csv`, `training_paired_effects.csv`, `paper_training_summary.csv` | `reproduction/ablation/analysis/generate_paper_analysis.py` |
| **Table 7** | Ten operating conditions (T0–T9) and paired rescue-rate generalisation results | `generalization/per_condition.csv`, `generalization/statistics.json` | `reproduction/generalization_paper_section_v1/analysis/analyze_results.py` |
| **Table 8** | Post-hoc descriptive non-rescued terminal outcomes (deceased & alive-unrescued) across T0–T9 | `generalization/terminal_outcomes_table8.csv`, `terminal_outcomes_table8.json` | `reproduction/generalization_paper_section_v1/analysis/compute_terminal_outcomes.py` |

---

## Quick Start for Editors and Reviewers

All verification checks, statistical reconstructions, figure regenerations, and saved-model evaluations below run **completely offline without any LLM API key or external model-service cost** after initial Python dependency installation.

### Platform and Runtime Requirements

- **Supported runtime wheel:** The compiled simulator package `code_for_reproduction/wheels/rescue_core-0.2.0-cp312-cp312-macosx_11_0_arm64.whl` targets **Apple Silicon macOS (`arm64`) with CPython 3.12** (verified on Python 3.12.14 with the 90 pinned packages in `requirements-verified.txt`). Windows, Linux, and Intel Macs cannot install this prebuilt binary wheel directly.
- **Disk space:** The compressed repository occupies ~68 MB on disk (`paper_training_data/` is ~48 MB). The first launcher run losslessly decompresses the 1,146 archived inputs into `paper_training_data/_workspaces/local/` (~168 MB of expanded data plus the code working copy); allow at least **350 MB** of free space before new experiment runs, plus space for `.venv/`.
- **All commands must be executed from `code_for_reproduction/`.** Do not run commands inside `paper_training_data/`.

### 1. Clone the Repository and Install the Environment

```bash
git clone https://github.com/DuanBH-code/Supplementary_Material_for_AEI.git
cd Supplementary_Material_for_AEI/code_for_reproduction
```

If [`uv`](https://docs.astral.sh/uv/getting-started/installation/) is not yet installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create an isolated Python 3.12.14 virtual environment and install all pinned dependencies plus the local `rescue_core` wheel:

```bash
uv venv --python 3.12.14 .venv && \
uv pip install --python .venv/bin/python \
  -r requirements-verified.txt \
  wheels/rescue_core-0.2.0-cp312-cp312-macosx_11_0_arm64.whl && \
source .venv/bin/activate && \
python --version
```

### 2. Run Integrity and Interface Checks

Verify the lossless archive integrity and run the 7-part simulator/training/evaluation smoke check:

```bash
python -B release_tools/run_with_data.py tests/test.py
```

On first execution, `run_with_data.py` checks every compressed and uncompressed SHA-256 hash in `paper_training_data/DATA_MANIFEST.json`, restores all 1,146 inputs into `paper_training_data/_workspaces/local/`, and runs 7 functional checks ending with:

```text
7 tests passed, 0 failed
```

To run the full unit and regression test suite (without API calls):

```bash
python -B -m unittest discover -s tests
```

### 3. Reconstruct All Manuscript Statistics, Tables, and Figures (Offline)

Run the following commands sequentially from `code_for_reproduction/` to recompute all trajectory, ablation, and generalisation statistics (Tables 4–8) and regenerate all quantitative manuscript figures (Figs. 4, 5, 7, 8, 9, 10, and 11) from archived records:

```bash
# 1. Trajectory statistics and tables (Figs. 4–5, 7–9)
python -B release_tools/run_with_data.py reproduction/trajectory/scripts/analyze_trials.py

# 2. Controlled ablation and inference-intervention analysis (Tables 4–6, Fig. 10)
python -B release_tools/run_with_data.py reproduction/ablation/analysis/generate_paper_analysis.py

# 3. Ten-condition generalisation bootstrap statistics (Table 7, Fig. 11)
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/analyze_results.py

# 4. Three-category terminal outcomes across T0–T9 (Table 8)
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/compute_terminal_outcomes.py

# 5. Quantitative manuscript figures (Figs. 4, 5, 7, 8, 9, 10)
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_data_figures_v3.py

# 6. Final cross-seed generalisation stability figure (Fig. 11)
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_fig8_legend_v5.py
```

All generated outputs are written inside the isolated workspace `paper_training_data/_workspaces/local/` so the archived inputs remain untouched:

- **Trajectory outputs:** `reproduction/trajectory/analysis/tables.md`, `analysis/data/`, `analysis/figures/`
- **Ablation outputs:** `reproduction/ablation/analysis/paper_training_summary.csv`, `training_paired_effects.csv`, `paper_inference_summary.csv`, `reproduction/ablation/figures/paper_analysis/`
- **Generalisation outputs:** `reproduction/generalization_paper_section_v1/data/statistics.json`, `per_condition.csv`, `terminal_outcomes_table8.{json,csv}`
- **Manuscript data figures:** `reproduction/paper/figures/*.png`

#### Regenerating Schematic Figures (Optional; Requires Google Chrome)

```bash
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_schematics_v2.py fig1 fig2 fig3
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_trial_0029_figure1_v5.py
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_graphical_abstract.py
```

---

## Optional Workflows: Saved-Model Evaluation, Retraining, and Autonomous Search

### Saved-Model Evaluation (Offline, No API Key)

Evaluate the included `D1` ablation checkpoint (training seed 0) on 1 or all 100 held-out test scenarios:

```bash
python -B release_tools/run_with_data.py reproduction/evaluate_ablation.py \
  --variant D1 --seed 0 --episodes 1 \
  --output reproduction/new_runs/D1_seed0_check.json
```

Use `--episodes 100` to evaluate the full 100-scenario test set.

### Retraining a Historical Policy (Offline, No API Key)

Run a 64-step smoke check of the initial baseline (`trial_0000`) or full-budget retraining of `trial_0029`:

```bash
# Quick 64-step functional check
python -B release_tools/run_with_data.py reproduction/train_trajectory_policy.py \
  --trial trial_0000 --seed 0 --smoke --episodes 1 \
  --output reproduction/new_runs/trial0000_smoke

# Full-budget retraining (seeds 0–4; verifies archived policy SHA-256 before training)
python -B release_tools/run_with_data.py reproduction/train_trajectory_policy.py \
  --trial trial_0029 --seed 0 \
  --output reproduction/new_runs/trial0029_seed0
```

See [`code_for_reproduction/reproduction/README.md`](code_for_reproduction/reproduction/README.md) for the complete ablation (19 variants × 10 seeds) and ten-condition generalisation training/evaluation protocols.

### Running a New Online Autonomous Research Session (Optional; Requires User API Key)

> **Model deprecation notice (`xiaomi/mimo-v2.5-pro`):** The 60 historical autonomous research rounds reported in the manuscript were conducted with `xiaomi/mimo-v2.5-pro` via OpenRouter. Because `xiaomi/mimo-v2.5-pro` has since been retired from OpenRouter, calling the historical default model ID will fail on new live runs. **All offline verification and reproduction workflows above**—including the 99 unit tests, 7 interface checks, all statistical reconstructions (Tables 4–8), all manuscript figures (Figs. 1–11), saved-model evaluation, and full RL policy retraining—**do not call any LLM API and remain 100% reproducible offline.**
>
> The six-agent codebase (`code_for_reproduction/agent/`) is model-agnostic (using standard tool-calling via `deepagents` and `ToolStrategy` with no `mimo`-specific API logic). To run a new live optimization session, simply set `OPTIMIZER_MODEL_ID` and `OPTIMIZER_EDITOR_MODEL_ID` in your local `.env` to any currently active OpenRouter model supporting tool calling and long context (sufficient for ~2,000-line Python files). Because a different backbone LLM and fresh random draws are used, newly generated trajectories will differ from the archived 60-round historical campaign.

No live API keys are included in this GitHub repository. To run a new LLM-driven optimization round starting from the initial baseline `scripts/rl.py`:

1. Create a local `.env` from the provided template in `code_for_reproduction/`, insert your own [OpenRouter API key](https://openrouter.ai/settings/keys), and replace `<active-tool-calling-model>` with an active OpenRouter model ID:
   ```bash
   cp .env.example .env
   # Edit .env and set:
   #   OPENROUTER_API_KEY=<your-key>
   #   OPTIMIZER_MODEL_ID=openrouter:<vendor>/<active-model>
   #   OPTIMIZER_EDITOR_MODEL_ID=openrouter:<vendor>/<active-model>
   ```
2. Initialize the isolated workspace Git repository and launch a single outer round:
   ```bash
   python -B release_tools/run_with_data.py --prepare
   set -a && source .env && set +a
   export OPTIMIZER_MAX_ROUNDS=1
   python -B release_tools/run_with_data.py --module agent.optimizer_main
   ```

---

## Compact Data Distribution & Verification Scope

To keep the repository well below GitHub file-size limits while preserving 100% statistical and figure reproducibility:

- **All 1,146 archived inputs** in `paper_training_data/` (scenario data, 50 historical candidates' training logs and episode records, all 190 ablation training/evaluation records, all 20 inference-intervention jobs, and all 7,000 generalisation episode records) are stored losslessly with `.xz` compression and verified byte-for-byte via [`paper_training_data/DATA_MANIFEST.json`](paper_training_data/DATA_MANIFEST.json) and [`code_for_reproduction/PACKAGE_LAYOUT.json`](code_for_reproduction/PACKAGE_LAYOUT.json).
- **Retained model checkpoints:** Includes the `D1` seed-0 ablation checkpoint, five historical `trial_0029` evaluation-weight checkpoints (exact original `policy.pth` weights retained; optimizer state omitted for compactness), and all five multi-seed variable-entity generalisation models (`seeds 20261002–20261006`).
- **Omitted ablation checkpoints:** The remaining 189 ablation checkpoints are omitted to stay under 50 MB; their complete per-episode evaluation records remain included, and their historical hashes are recorded under `omitted_ablation_checkpoints` in `DATA_MANIFEST.json`. Any variant/seed can be retrained independently using the included scripts.

For complete file-by-file documentation, refer to:
- [`code_for_reproduction/README.md`](code_for_reproduction/README.md) — full code setup, troubleshooting, and file reference
- [`code_for_reproduction/reproduction/README.md`](code_for_reproduction/reproduction/README.md) — detailed experiment reproduction commands
- [`paper_training_data/README.md`](paper_training_data/README.md) — complete 1,146-file data archive reference

---

## License, Data Attribution, and Third-Party Notices

- **Code (`code_for_reproduction/`):** Released under the [MIT License](LICENSE).
- **Manuscript Figures and Experimental Data (`manuscript_figures/`, `manuscript_data/`, and archived evaluation records in `paper_training_data/`):** Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE](LICENSE)).
- **OpenStreetMap Data:** The simulated 2 km × 2 km urban earthquake-rescue road and building network is derived from OpenStreetMap data. © OpenStreetMap contributors, distributed under the [Open Data Commons Open Database License 1.0 (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/) ([copyright notice](https://www.openstreetmap.org/copyright)).
- **Third-Party Software:** See [`code_for_reproduction/NOTICES.md`](code_for_reproduction/NOTICES.md) for attributions and licenses of bundled/referenced third-party packages.

---

## Citation

If you use this codebase, benchmark, or experimental dataset, please cite our manuscript:

```bibtex
@article{wang2026auditable,
  title   = {Auditable multi-agent autonomous research for reinforcement-learning policy discovery in urban earthquake rescue},
  author  = {Wang, Chen and Duan, Bo-Chi and Xu, Li-Jia and Chan, Tak-Ming and Elghazouli, Ahmed and Jiang, Jia-Jun and Zhang, Han-Bo and Guo, An-Xin and Li, Hui},
  journal = {Advanced Engineering Informatics},
  year    = {2026},
  note    = {Under review}
}
```
