# Multi-Agent Reinforcement Learning for Earthquake Rescue Dispatch

This package contains the earthquake-rescue simulator, policies, training and evaluation code, statistical analyses, figures, and an autonomous research workflow. The author's development repository is not required. This README is the starting point for reviewers using the materials for the first time.

For a first review, follow sections 1–4. Saved-model evaluation, retraining and autonomous optimization are optional. A [complete file reference](#9-complete-file-reference) explains every distributed code file; the [companion README](../paper_training_data/README.md#complete-file-reference) explains every data file.

## Verified offline workflow

On 29 October 2026, the compact distribution was exercised with CPython 3.12.14 and all 90 dependency versions specified in `requirements-verified.txt`. The first-use interface check, all four commands in section 4, the D1 seed-0 one-episode evaluation, the 64-step initial-policy training check, the five historical evaluation models, independent Git initialization and 99 regression tests passed. Network access was disabled during these checks; no model-service credit was used.

This verification covers the documented offline reproduction path. Full-budget retraining and a new online optimization trajectory were not run as part of this check. New training can produce different numerical results; online optimization additionally depends on a valid key, available credit and model-service availability.

## 1. Place the two packages together

Extract both archives into the same parent directory, retaining these names:

```text
chosen-parent-directory/
├── code_for_reproduction/       # Code, configuration, requirements and runtime wheel
└── paper_training_data/    # Scenarios, checkpoints, logs and recorded results
```

The data package is not a standalone application: it requires no separate environment installation and has no program to launch. Programs in the code package read its contents. Both packages are needed for training, saved-model evaluation and reproduction of the recorded results. Run all commands from `code_for_reproduction/`, not from the data directory.

The supplied runtime wheel requires an Apple Silicon Mac (`arm64`) and CPython 3.12. The verified host used macOS 27.0.1 and Python 3.12.14. Windows, Linux and Intel Macs cannot install this wheel directly; other macOS versions have not been verified.

Initial installation requires internet access to download Python and third-party packages from their distribution services. No Python installation is needed before following section 2. The compact archived inputs occupy approximately 48 MB including documentation. The launcher losslessly expands them into approximately 168 MB of data in the working copy; allow at least 300 MB for code and restored inputs before new experiment outputs. Allow additional space for Python, dependencies and download caches. Interface checks, statistical reconstruction and saved-model evaluation require no language-model API key.

### Initial baseline and archived optimized policies

`scripts/` contains the initial implementation used to start a new optimization session. In particular, `scripts/rl.py` is the unoptimized masked-PPO baseline and is byte-identical to `reproduction/trajectory/policies/trial_0000.py`; `scripts/rl_summary.json` describes this initial baseline.

The SHA-256 of the initial `scripts/rl.py` is `a5cfc897dbc98b39e40cda34c17c5d9da9c15fe26b67b20bde76e8f788d08c39`.

The 50 historical policy snapshots remain in `reproduction/trajectory/policies/`. The optimized saved models, evaluation records and derived statistics belong to those historical policies and the separately defined ablation/generalization implementations. Use the reproduction commands below to inspect or evaluate them. The initial baseline is not the final optimized policy.

## 2. Install the environment

### Open a terminal in the code directory

Open Terminal on macOS. Type `cd `, including the trailing space, drag the extracted `code_for_reproduction` folder into the terminal, and press Return. Check the location and expected files:

```bash
pwd
ls README.md requirements-verified.txt wheels ../paper_training_data/DATA_MANIFEST.json
```

The current path should end in `code_for_reproduction`; the second command should list the files without a missing-file error. Run every subsequent command from this directory.

### Install uv if needed

Check whether uv is available:

```bash
uv --version
```

If a version is displayed, proceed to environment creation. If the command is missing, install uv and expose it in the current terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

The last line should display a uv version number. If it still reports a missing command, reopen Terminal and repeat the `PATH` command above.

See the official [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### Create Python and install the project

Run the complete block:

```bash
uv venv --python 3.12.14 .venv && \
uv pip install --python .venv/bin/python \
  -r requirements-verified.txt \
  wheels/rescue_core-0.2.0-cp312-cp312-macosx_11_0_arm64.whl && \
source .venv/bin/activate && \
python --version
```

uv discovers Python 3.12.14 or downloads it when missing. A global `python` or `python3.12` command is not required. The `&&` operators stop subsequent steps if a command fails. After downloads and installation finish, the final line should be:

```text
Python 3.12.14
```

See the official [Python installation guide](https://docs.astral.sh/uv/guides/install-python/). Install both the pinned requirements and the project wheel. The ablation archive's `requirements-portable.txt` records its historical environment; use the root `requirements-verified.txt` for this installation.

In each new terminal, enter the code directory again and activate the environment:

```bash
source .venv/bin/activate
python --version
```

If `.venv/bin/activate` is missing, first check the working directory and complete environment creation. The locally generated `.venv/` directory is not part of the code archive to redistribute.

## 3. Run the first check

With the environment activated, run:

```bash
python -B release_tools/run_with_data.py tests/test.py
```

The launcher verifies compressed and original input hashes, copies the code and restores data into `paper_training_data/_workspaces/local/`. The first restoration may take some time. No manual decompression is needed. Later commands reuse this workspace when code and data identities match. It prints `Run workspace:` followed by the actual path, then runs seven interface checks including 64 training steps, checkpoint saving and one evaluation episode. Success ends with:

```text
7 tests passed, 0 failed
```

This is a small functional check, not the complete training experiment. It needs no model-service credentials. Subsequent training and analysis outputs are also written into the workspace, preserving archived inputs. There is no command to run inside the data package.

For a different data location, set `RESCUE_DATA_DIR` to its absolute path or pass `--data-dir` before the target script. The examples here use the default sibling layout.

## 4. Reconstruct statistics and figures

Run these commands one at a time, waiting for each to finish. They read saved experimental records without retraining or calling language-model services:

```bash
python -B release_tools/run_with_data.py reproduction/trajectory/scripts/analyze_trials.py
python -B release_tools/run_with_data.py reproduction/ablation/analysis/generate_paper_analysis.py
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/analyze_results.py
python -B release_tools/run_with_data.py reproduction/generalization_paper_section_v1/analysis/compute_terminal_outcomes.py
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_data_figures_v3.py
python -B release_tools/run_with_data.py reproduction/paper/scripts/render_fig8_legend_v5.py
```

Outputs are relative to `paper_training_data/_workspaces/local/`:

| Review task | Main outputs |
| --- | --- |
| Optimization trajectory | `reproduction/trajectory/analysis/tables.md` and `reproduction/trajectory/analysis/figures/` |
| Ablation and inference interventions | `reproduction/ablation/analysis/paper_training_summary.csv` and `reproduction/ablation/figures/paper_analysis/` |
| Multi-seed generalization & Table 8 | `reproduction/generalization_paper_section_v1/data/statistics.json`, `terminal_outcomes_table8.{json,csv}` and adjacent CSV files |
| Manuscript data figures (Figs. 4, 5, 7–11) | PNG files in `reproduction/paper/figures/` |

The first four commands recompute statistics from their archived experimental records. The final two figure scripts read the archived manuscript figure inputs; they do not automatically replace those inputs with the preceding commands' new outputs. See [reproduction instructions](reproduction/README.md) for saved-model evaluation, retraining and schematic figure scripts (Figs. 1–3, 6 and Graphical Abstract); schematic renderers require Google Chrome (or Node.js with `sharp` for Fig. 6).

## 5. Saved-model evaluation and retraining (optional)

This compact distribution retains every archived training/evaluation record and the inputs needed for all statistical reconstructions. Its saved models include the D1 seed-0 ablation checkpoint, five historical trial_0029 evaluation checkpoints and the five generalization models. The five historical evaluation archives retain the original policy weights without optimizer/training state; they are loaded through the documented historical inference code and cannot resume the original optimizer. The other 189 ablation checkpoints are omitted to reduce download size; their recorded results remain available. To re-evaluate another ablation variant or training seed, first train it in an independent run using the [reproduction instructions](reproduction/README.md#2-ablation-and-inference-interventions).

To test the included D1 checkpoint for training seed 0 on one held-out scenario:

```bash
python -B release_tools/run_with_data.py reproduction/evaluate_ablation.py \
  --variant D1 --seed 0 --episodes 1 \
  --output reproduction/new_runs/D1_seed0_check.json
```

Success prints an episode count and output path. The JSON is created at `paper_training_data/_workspaces/local/reproduction/new_runs/D1_seed0_check.json`. Set `--episodes 100` to evaluate all 100 original test seeds. Choose a new output filename for each evaluation; existing result files are not overwritten. This command loads the checkpoint with its archived ablation implementation, rather than the initial `scripts/rl.py`.

For a 64-step training check of the historical initial policy:

```bash
python -B release_tools/run_with_data.py reproduction/train_trajectory_policy.py \
  --trial trial_0000 --seed 0 --smoke --episodes 1 \
  --output reproduction/new_runs/trial0000_smoke
```

To retrain the historical trial_0029 policy using its recorded budget:

```bash
python -B release_tools/run_with_data.py reproduction/train_trajectory_policy.py \
  --trial trial_0029 --seed 0 \
  --output reproduction/new_runs/trial0029_seed0
```

Training seeds are 0–4. The entrypoint verifies the selected historical policy hash before training. Smoke mode is a functional check, not a reproduction of full-budget performance. Full-budget retraining can take substantially longer and does not promise bitwise-identical results on different hardware or library versions. See [experiment reproduction instructions](reproduction/README.md) for the full ablation and generalization matrices.

## 6. Start a new autonomous research session (optional)

This generates a new optimization trajectory and requires Git and model-service access. The interface checks, statistical reconstruction, figure generation, saved-model evaluation and RL retraining above do not require an API key or consume model-service credit.

### Model deprecation notice and API key configuration

The 60 historical autonomous rounds archived in this repository were run using `openrouter:xiaomi/mimo-v2.5-pro`. That hosted model has since been retired on OpenRouter; invoking the historical default model ID in a new live session will fail. Because all 50 historical policy snapshots, training logs and evaluation records are archived locally, offline verification and reproduction of every manuscript result are completely unaffected.

The six-agent framework (`agent/`) is provider- and model-agnostic (using standard tool-calling structured outputs with no `mimo`-specific logic). To run a new live session, select any currently active OpenRouter model that supports tool calling and long context (~2,000-line Python files) and configure it via `OPTIMIZER_MODEL_ID` and `OPTIMIZER_EDITOR_MODEL_ID`. Note that running with a replacement LLM produces a new optimization trajectory rather than reproducing the historical 60-round trajectory verbatim.

For security, no live API credential is committed to this GitHub repository. `.env.example` provides an empty `OPENROUTER_API_KEY` field and model placeholders. Create a key in [OpenRouter key settings](https://openrouter.ai/settings/keys) (see the [OpenRouter authentication documentation](https://openrouter.ai/docs/api_reference/authentication)), copy `.env.example` to a local `.env` file, and fill in both your key and an active OpenRouter model ID:

```bash
cp .env.example .env
# Edit .env locally and set:
#   OPENROUTER_API_KEY=<your-key>
#   OPTIMIZER_MODEL_ID=openrouter:<vendor>/<active-model>
#   OPTIMIZER_EDITOR_MODEL_ID=openrouter:<vendor>/<active-model>
```

`.env` is listed in `.gitignore` and is never copied into the runtime workspace. Keep personal credentials local and never commit `.env` to Git.

### Run a one-round autonomous optimization test

Confirm Git is available with `git --version`. If necessary, follow [Apple's command-line tools installation guide](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/). With the Python environment activated, enter `code_for_reproduction/` and initialize the independent workspace repository:

```bash
python -B release_tools/run_with_data.py --prepare
```

Then execute the complete block below from `code_for_reproduction/`. It loads your local `.env` without printing its contents and runs a single outer optimization round:

```bash
if [ -f PACKAGE_LAYOUT.json ] && [ -f .env ]; then
  set -a
  source .env
  set +a
  export OPTIMIZER_MAX_ROUNDS=1
  if [ -n "$OPENROUTER_API_KEY" ]; then
    python -B release_tools/run_with_data.py --module agent.optimizer_main
  else
    printf '%s\n' 'OPENROUTER_API_KEY is empty; no optimization was started.'
  fi
else
  printf '%s\n' 'Enter code_for_reproduction and create a local .env from .env.example first.'
fi
```

`OPTIMIZER_MAX_ROUNDS=1` limits the outer optimization loop to one round. Training and evaluation within that round still use their configured budgets; this is separate from the 64-step interface check. Increase the round limit only if a longer run and sufficient credit are intended.

| Setting | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | User-provided OpenRouter API credential |
| `OPTIMIZER_MODEL_ID` | Model used by the regular research roles |
| `OPTIMIZER_EDITOR_MODEL_ID` | Model used by the code-editing role |
| `OPTIMIZER_MAX_ROUNDS` | Outer optimization-round limit; the command above selects one round |
| `FULL_EVAL_MAX_PARALLEL_SEEDS` | Maximum number of training seeds evaluated in parallel |

Credentials are inherited through the process environment; `.env` is not copied into the workspace. The editable policy is the workspace's initial-baseline `scripts/rl.py`. A new session starts from this baseline. New training records go to `run/`; optimization graphs, best results and memory go to `agent_logs/`, all relative to the workspace root. Historical evaluated policies remain under `reproduction/trajectory/policies/`.

## 7. Files and output locations

| Location in the code package | Purpose |
| --- | --- |
| `scripts/` | Initial baseline, simulator, expert heuristic, evaluation diagnostics and initial summaries |
| `agent/` | Optimization entrypoint, configuration, operations and research-role implementations |
| `reproduction/` | Historical policy snapshots, controlled experiments, statistical analysis and figure scripts |
| `tests/` | Interface and behavior checks |
| `wheels/` | Runtime component for the supported platform and Python version |
| `release_tools/` | Data lookup, workspace creation and execution helpers |
| `requirements-verified.txt` | Pinned dependencies for the installation steps in this README |
| `PACKAGE_LAYOUT.json` | Expected data-package layout and manifest identity |

The data package's `DATA_MANIFEST.json` records each restored path, original byte size and original SHA-256. A `storage` record gives the shipped path, XZ compression, compressed size and compressed SHA-256. The launcher checks both stored and restored identities when creating a workspace. The five historical evaluation archives were repacked without training state; their retained policy-weight hashes and original archive identities are recorded under `evaluation_checkpoint_repacking`. The manifest also lists the 189 ablation checkpoints omitted from this compact distribution. Historical policy hashes are recorded in `reproduction/trajectory/policy_index.json`.

All output paths in this README refer to the workspace, not the original code folder or archived data. For example, `reproduction/new_runs/example.json` resolves below `paper_training_data/_workspaces/local/` after launch.

For a custom data location, replace `/absolute/path/to/paper_training_data` with its actual path:

```bash
export RESCUE_DATA_DIR="/absolute/path/to/paper_training_data"
python -B release_tools/run_with_data.py tests/test.py
```

Alternatively, provide the path directly to the launcher:

```bash
python -B release_tools/run_with_data.py \
  --data-dir "/absolute/path/to/paper_training_data" tests/test.py
```

If you need a separate run or changed the code, create a new named workspace:

```bash
python -B release_tools/run_with_data.py --workspace-name review2 tests/test.py
```

Use `--workspace-name review2` before the target script in every subsequent command belonging to that run. Outputs then reside under the selected data package's `_workspaces/review2/`. Workspace options must precede the target script; options such as `--episodes` and `--output` follow the target script.

## 8. Troubleshooting and packaging

| Problem | Action |
| --- | --- |
| `uv` is missing | Complete uv installation and the `PATH` step in section 2 |
| `python3.12` is missing | Use the uv environment creation command; a global Python command is not required |
| `python` is missing | Enter the code directory and activate `.venv` |
| Requirements or activation file missing | Check the current directory, then complete the installation steps |
| Dependency download fails | Restore connectivity to the Python download source and PyPI, then retry the dependency installation command |
| `rescue_core` is missing | Install the pinned requirements and local wheel into the same environment |
| Data package missing | Check sibling folder names and `paper_training_data/DATA_MANIFEST.json` |
| Unsupported wheel | Check macOS, `arm64` and CPython 3.12 compatibility |
| `.env` is missing or its key field is empty | Copy `.env.example` to `.env` and supply your own OpenRouter key and an active model ID as described in section 6; the checks in sections 3–5 do not require an API key |
| OpenRouter reports `xiaomi/mimo-v2.5-pro` unavailable or model not found | `xiaomi/mimo-v2.5-pro` was retired after the historical experiment; set `OPTIMIZER_MODEL_ID` and `OPTIMIZER_EDITOR_MODEL_ID` in `.env` to any currently active tool-calling OpenRouter model (section 6) |
| API credit or key limit is exhausted | Top up your OpenRouter account or use a different key; the checks in sections 3–5 do not require API credit |
| Requested ablation checkpoint is not included | Use the supplied D1 seed-0 checkpoint or train the desired variant/seed in a new run; archived statistics do not require the omitted checkpoints |
| Output already exists | Choose a new output filename or directory |
| Code or data identity changed | Add `--workspace-name review2` before the target script and use that name in subsequent commands; results go to `_workspaces/review2/` |

Exclude local `.venv/`, generated `_workspaces/`, editor histories, caches and any personal `.env` credentials when redistributing. Retain the empty `.env.example` configuration template. See [third-party notices](NOTICES.md).

- [Detailed experiment reproduction instructions](reproduction/README.md)
- [Third-party notices](NOTICES.md)

## 9. Complete file reference

This reference describes all distributed files in the code package, including hidden configuration templates. Paths are relative to `code_for_reproduction/`. Expand a group to inspect individual files. The [data-package file reference](../paper_training_data/README.md#complete-file-reference) describes every companion data file.

The runnable workflow and historical experiment paths retain their original names. The launcher restores compressed inputs to their original paths in the working copy. Installation, model-service configuration and credential handling are described in sections 1-6; no credential values are included in this repository.

The data-storage checks can be run separately without training or API calls:

```bash
python -B -m unittest tests.test_data_package
```

<details>
<summary>Top-level files and installation notes (11 files)</summary>

| File | Purpose and use |
| --- | --- |
| `.env.example` | Configuration template with an empty API-key field. Copy locally to `.env` only if running an optional online optimization session. |
| `.gitattributes` | Text and line-ending rules used when creating the independent local experiment repository. |
| `.gitignore` | Exclusions for local environments, credentials, editor metadata and newly generated experiment outputs. |
| `NOTICES.md` | Third-party attribution, scenario-data license notices and historical provenance notes. |
| `PACKAGE_LAYOUT.json` | Companion package names, archived and stored data sizes, compact-distribution identifier and pinned manifest SHA-256. |
| `README.md` | First-use installation, review commands, credential configuration, output locations and this complete file reference. |
| `docs/INSTALL.md` | Navigation links to the authoritative installation and reviewer instructions in this README. |
| `requirements-verified.txt` | Exact Python dependency versions used by the documented and verified installation. |
| `requirements.txt` | Direct project dependency requirements; use requirements-verified.txt for the documented reviewer installation. |
| `wheels/README.md` | Supported operating system, processor and Python version for the runtime distribution. |
| `wheels/rescue_core-0.2.0-cp312-cp312-macosx_11_0_arm64.whl` | Installable runtime component for CPython 3.12 on Apple Silicon macOS; install with the pinned dependencies. |

</details>

<details>
<summary>Optimization workflow (17 files)</summary>

| File | Purpose and use |
| --- | --- |
| `agent/__init__.py` | Python package marker for the optimization workflow. |
| `agent/candidate_workspace.py` | Runtime interface for isolated candidate editing and workspace operations. |
| `agent/config.py` | Shared paths, evaluation settings, training budgets, concurrency limits and model configuration. |
| `agent/deepagents_factory.py` | Constructs the research roles with their registered tools and structured response formats. |
| `agent/optimizer_main.py` | Entrypoint for starting a new optimization session from the initial baseline. |
| `agent/s3_controller.py` | Runtime interface for the candidate-editing stage. |
| `agent/schemas.py` | Structured request, response and result definitions exchanged by the optimization workflow. |
| `agent/subagents/__init__.py` | Python package marker for the research-role builders. |
| `agent/subagents/code_editor.py` | Builds the role that proposes policy-code edits. |
| `agent/subagents/direction.py` | Builds the role that selects a concrete policy-improvement plan. |
| `agent/subagents/graph_initializer.py` | Builds the role that describes the initial evaluated policy in the optimization history. |
| `agent/subagents/memory_curator.py` | Builds the role that summarizes earlier results for the next optimization round. |
| `agent/subagents/patch_conformance.py` | Builds the role that reviews a proposed code change against the selected plan. |
| `agent/subagents/rl_state_summarizer.py` | Builds the role that summarizes the current policy implementation. |
| `agent/subagents/verifier.py` | Builds the role that interprets a completed training and evaluation result. |
| `agent/tools.py` | Project operations used by the optimization workflow, including training, evaluation and result handling. |
| `agent/trace_recorder.py` | Records new optimization-session calls and transitions for later inspection. |

</details>

<details>
<summary>Workspace and launch helpers (5 files)</summary>

| File | Purpose and use |
| --- | --- |
| `release_tools/__init__.py` | Python package marker for the launcher and workspace helpers. |
| `release_tools/package_layout.py` | Locates the companion data, verifies stored and original hashes, and restores losslessly compressed inputs. |
| `release_tools/preflight.py` | Checks that optimization uses an independent workspace repository. |
| `release_tools/prepare_workspace.py` | Initializes local Git in the copied experiment workspace for a new optimization run. |
| `release_tools/run_with_data.py` | Reviewer launcher: verifies the compact data package, expands an independent working copy and runs the selected program there. |

</details>

<details>
<summary>Initial baseline and simulator (8 files)</summary>

| File | Purpose and use |
| --- | --- |
| `scripts/__init__.py` | Python package marker for the initial simulator and policy implementation. |
| `scripts/env_summary.json` | Structured description of the simulator interface and environment behavior. |
| `scripts/eval_diagnostics.py` | Shared evaluation rollouts for operational diagnostics measured consistently across policies. |
| `scripts/heuristic.py` | Expert heuristic dispatch policy and policy-evaluation utilities. |
| `scripts/main.py` | Runs heuristic evaluation, baseline training and policy evaluation under a named run. |
| `scripts/quake_rescue_env.py` | Earthquake-rescue simulator, scenario loader, unit types, observations and action masks. |
| `scripts/rl.py` | Initial masked-PPO baseline and training interface, identical to the archived trial_0000 policy. |
| `scripts/rl_summary.json` | Structured summary of the supplied initial baseline. |

</details>

<details>
<summary>Runnable checks (9 files)</summary>

| File | Purpose and use |
| --- | --- |
| `tests/__init__.py` | Python package marker for the runnable checks. |
| `tests/test.py` | First-use interface check, including a short train-save-evaluate cycle; expected result: 7 tests passed, 0 failed. |
| `tests/test_agent_candidate_workspace.py` | Checks candidate-workspace behavior using temporary repositories. |
| `tests/test_agent_evaluation_identity.py` | Checks consistency between policy identity, cached evaluations and recorded results. |
| `tests/test_agent_git_checkout.py` | Checks policy-file normalization when switching local Git revisions. |
| `tests/test_agent_s3_controller.py` | Checks candidate-editing stage behavior using simulated role responses. |
| `tests/test_agent_trace_recorder.py` | Checks recording and rendering of new optimization-session traces. |
| `tests/test_data_package.py` | Checks exact data restoration, corruption detection, expansion-size limits, manifest paths, uncompressed inputs and exclusion of credentials/editor history; no training or API calls. |
| `tests/test_submission_native_state.py` | Checks runtime state continuity and local-Git result handling. |

</details>

<details>
<summary>Reproduction entrypoints (5 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/README.md` | Commands and expected output locations for trajectory, ablation, generalization and manuscript reproduction. |
| `reproduction/evaluate_ablation.py` | Re-evaluates the included D1 seed-0 checkpoint without overwriting archived results; explains when another requested checkpoint is not included. |
| `reproduction/prepare_ablation_run.py` | Creates an independent directory for new ablation training and evaluation. |
| `reproduction/prepare_generalization_run.py` | Creates an independent directory for repeating the generalization experiment. |
| `reproduction/train_trajectory_policy.py` | Retrains one hash-verified historical policy into a new output directory; also offers a short smoke mode. |

</details>

<details>
<summary>Historical trajectory policies and analysis (52 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/trajectory/policies/trial_0000.py` | Frozen policy snapshot for trial_0000; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0001.py` | Frozen policy snapshot for trial_0001; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0002.py` | Frozen policy snapshot for trial_0002; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0003.py` | Frozen policy snapshot for trial_0003; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0004.py` | Frozen policy snapshot for trial_0004; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0005.py` | Frozen policy snapshot for trial_0005; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0007.py` | Frozen policy snapshot for trial_0007; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0008.py` | Frozen policy snapshot for trial_0008; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0009.py` | Frozen policy snapshot for trial_0009; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0010.py` | Frozen policy snapshot for trial_0010; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0011.py` | Frozen policy snapshot for trial_0011; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0012.py` | Frozen policy snapshot for trial_0012; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0013.py` | Frozen policy snapshot for trial_0013; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0014.py` | Frozen policy snapshot for trial_0014; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0015.py` | Frozen policy snapshot for trial_0015; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0016.py` | Frozen policy snapshot for trial_0016; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0017.py` | Frozen policy snapshot for trial_0017; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0018.py` | Frozen policy snapshot for trial_0018; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0019.py` | Frozen policy snapshot for trial_0019; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0020.py` | Frozen policy snapshot for trial_0020; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0021.py` | Frozen policy snapshot for trial_0021; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0022.py` | Frozen policy snapshot for trial_0022; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0023.py` | Frozen policy snapshot for trial_0023; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0024.py` | Frozen policy snapshot for trial_0024; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0025.py` | Frozen policy snapshot for trial_0025; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0026.py` | Frozen policy snapshot for trial_0026; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0027.py` | Frozen policy snapshot for trial_0027; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0028.py` | Frozen policy snapshot for trial_0028; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0029.py` | Frozen policy snapshot for trial_0029; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0031.py` | Frozen policy snapshot for trial_0031; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0032.py` | Frozen policy snapshot for trial_0032; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0033.py` | Frozen policy snapshot for trial_0033; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0034.py` | Frozen policy snapshot for trial_0034; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0035.py` | Frozen policy snapshot for trial_0035; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0036.py` | Frozen policy snapshot for trial_0036; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0037.py` | Frozen policy snapshot for trial_0037; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0038.py` | Frozen policy snapshot for trial_0038; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0039.py` | Frozen policy snapshot for trial_0039; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0040.py` | Frozen policy snapshot for trial_0040; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0041.py` | Frozen policy snapshot for trial_0041; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0042.py` | Frozen policy snapshot for trial_0042; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0043.py` | Frozen policy snapshot for trial_0043; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0050.py` | Frozen policy snapshot for trial_0050; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0051.py` | Frozen policy snapshot for trial_0051; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0052.py` | Frozen policy snapshot for trial_0052; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0054.py` | Frozen policy snapshot for trial_0054; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0057.py` | Frozen policy snapshot for trial_0057; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0058.py` | Frozen policy snapshot for trial_0058; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0059.py` | Frozen policy snapshot for trial_0059; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policies/trial_0060.py` | Frozen policy snapshot for trial_0060; the reproduction entrypoint checks its recorded hash before training. |
| `reproduction/trajectory/policy_index.json` | Historical policy paths, commit descriptions and SHA-256 hashes for all 50 candidate snapshots. |
| `reproduction/trajectory/scripts/analyze_trials.py` | Reconstructs trajectory statistics, paired comparisons, training curves and figures from archived experiment inputs. |

</details>

<details>
<summary>Ablation experiment (43 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/ablation/analysis/generate_paper_analysis.py` | Reconstructs ablation tables, paired effects, confidence intervals, figures and English reports from frozen results. |
| `reproduction/ablation/analyze_holdout.py` | Reconstructs the held-out saved-model comparison and its uncertainty interval. |
| `reproduction/ablation/analyze_inference.py` | Analyzes the completed saved-policy component-removal evaluations and writes an English report. |
| `reproduction/ablation/build_variants.py` | Constructs the controlled policy variants from frozen historical source files. |
| `reproduction/ablation/configs/frozen_run_manifest.json` | Original historical ablation input and runner identities. Repacked evaluation-archive identities are separately recorded in the companion DATA_MANIFEST.json. |
| `reproduction/ablation/configs/protocol.json` | Training and evaluation protocol, including budgets and seed rules for the ablation study. |
| `reproduction/ablation/configs/variants.json` | Definitions, source identities, aliases and planned comparisons for the controlled variants. |
| `reproduction/ablation/experiment.py` | Runs ablation training, checkpoint selection, inference interventions and heuristic evaluation. |
| `reproduction/ablation/requirements-portable.txt` | Dependency versions recorded for the historical ablation experiment; a separate environment specification. |
| `reproduction/ablation/sources/__init__.py` | Python package marker for the frozen ablation support sources. |
| `reproduction/ablation/sources/eval_diagnostics.py` | Historical diagnostic evaluator used by the ablation experiment. |
| `reproduction/ablation/sources/heuristic.py` | Historical expert heuristic used as the ablation reference policy. |
| `reproduction/ablation/sources/quake_rescue_env.py` | Historical simulator implementation retained for the controlled ablation experiment. |
| `reproduction/ablation/sources/trial_0000.py` | Frozen historical policy trial_0000, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0012.py` | Frozen historical policy trial_0012, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0015.py` | Frozen historical policy trial_0015, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0017.py` | Frozen historical policy trial_0017, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0019.py` | Frozen historical policy trial_0019, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0025.py` | Frozen historical policy trial_0025, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0027.py` | Frozen historical policy trial_0027, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/trial_0029.py` | Frozen historical policy trial_0029, retained as a source for constructing controlled ablation variants. |
| `reproduction/ablation/sources/variants/A0.py` | Controlled variant A0: Entity attention, no direct attention logits. |
| `reproduction/ablation/sources/variants/A1.py` | Controlled variant A1: A0 plus direct attention logits. |
| `reproduction/ablation/sources/variants/A2.py` | Controlled variant A2: A1 plus peer-logit suppression. |
| `reproduction/ablation/sources/variants/A3_correct.py` | Controlled variant A3_correct: A2 plus observable correctly indexed features. |
| `reproduction/ablation/sources/variants/A3_original.py` | Controlled variant A3_original: A2 plus historical misindexed features. |
| `reproduction/ablation/sources/variants/B0.py` | Controlled variant B0: Historical flat PPO, 262144 steps. |
| `reproduction/ablation/sources/variants/B1.py` | Controlled variant B1: Flat PPO, matched long budget and checkpoint selection. |
| `reproduction/ablation/sources/variants/D0.py` | Controlled variant D0: Historical 0029 parent: no distance branch. |
| `reproduction/ablation/sources/variants/D1.py` | Controlled variant D1: Exact historical 0029 implementation. |
| `reproduction/ablation/sources/variants/D1_fixed.py` | Controlled variant D1_fixed: Historical small distance, explicitly fixed bias parameters. |
| `reproduction/ablation/sources/variants/D2.py` | Controlled variant D2: Normalized distance once, explicit fixed scale. |
| `reproduction/ablation/sources/variants/D3.py` | Controlled variant D3: Normalized distance once, trainable distance scale. |
| `reproduction/ablation/sources/variants/H1_isolated.py` | Controlled variant H1_isolated: Current-state auxiliary targets, head outputs detached from PPO. |
| `reproduction/ablation/sources/variants/H1_original.py` | Controlled variant H1_original: Observed backlog plus original current-state auxiliary training. |
| `reproduction/ablation/sources/variants/H2_future.py` | Controlled variant H2_future: Future per-building rescue/death events, head outputs detached from PPO. |
| `reproduction/ablation/sources/variants/O1.py` | Controlled variant O1: Historical 0029 with all missing optimizer parameters registered. |
| `reproduction/ablation/sources/variants/R0.py` | Controlled variant R0: Correct features, passivity penalty off. |
| `reproduction/ablation/sources/variants/R2_counter.py` | Controlled variant R2_counter: Correct features plus historical backlog counter. |
| `reproduction/ablation/sources/variants/R3_observed.py` | Controlled variant R3_observed: Correct features plus observable backlog. |
| `reproduction/ablation/sources/variants/__init__.py` | Python package marker for the controlled variant implementations. |
| `reproduction/ablation/summarize.py` | Summarizes completed ablation jobs and writes tables and an English results report. |
| `reproduction/ablation/verify_variants.py` | Checks variant definitions and implementation contracts before a new training run. |

</details>

<details>
<summary>Generalization experiment (23 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/generalization_fusion_multiseed_v1/build_manifest.py` | Builds a local input manifest for an independent generalization run. |
| `reproduction/generalization_fusion_multiseed_v1/configs/fusion_config.json` | Five training seeds, policy settings, training budget, deployment settings and evaluation configuration. |
| `reproduction/generalization_fusion_multiseed_v1/configs/protocol.json` | Scenario cells, resource compositions and seed rules for the generalization experiment. |
| `reproduction/generalization_fusion_multiseed_v1/environment.yml` | Historical environment specification for the generalization experiment. |
| `reproduction/generalization_fusion_multiseed_v1/fusion_dispatcher.py` | Deployment dispatcher combining the trained generalization network with the recorded dispatch settings. |
| `reproduction/generalization_fusion_multiseed_v1/fusion_policy.py` | Generalization network, variable-size observation adapter and model save/load functions. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/__init__.py` | Python package marker for the generalization experiment helpers. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/analysis.py` | Aggregates verified complete jobs and computes experiment summaries. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/common.py` | Shared experiment paths, input identities, file operations and run metadata. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/contracts.py` | Checks observation, action and policy interfaces before a new experiment. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/environment.py` | Wraps the historical simulator with dynamic scenarios and padded policy observations. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/evaluation.py` | Shared scenario evaluator, heuristic references and test-seed utilities. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/jobs.py` | Defines resumable experiment jobs and their dependencies. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/policy.py` | Relational policy network, training adapter and portable model loading utilities. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/scheduler.py` | Schedules local experiment processes and manages job locks. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/training.py` | PPO training and validation-based model selection for the generalization helper workflow. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/transfer.py` | Exports and imports completed experiment jobs while retaining their identities. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/vendor/__init__.py` | Python package marker for the historical generalization support sources. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/vendor/environment.py` | Historical simulator implementation used by the generalization experiment. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/vendor/heuristic.py` | Historical expert heuristic used by the generalization experiment. |
| `reproduction/generalization_fusion_multiseed_v1/genlab/vendor/historical_policy.py` | Frozen historical rescue policy retained as a generalization reference implementation. |
| `reproduction/generalization_fusion_multiseed_v1/requirements.txt` | Pinned dependencies recorded for the historical generalization experiment. |
| `reproduction/generalization_fusion_multiseed_v1/run_multiseed.py` | Primary generalization runner for training, policy evaluation, baselines, aggregation and interface checks. |

</details>

<details>
<summary>Generalization statistical analysis (3 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/generalization_paper_section_v1/analysis/analyze_results.py` | Checks saved generalization records and reconstructs statistics and CSV tables without retraining. |
| `reproduction/generalization_paper_section_v1/analysis/compute_terminal_outcomes.py` | Recomputes three-category terminal survivor outcomes across all ten operating conditions (Manuscript Table 8) directly from raw episode evaluation logs. |
| `reproduction/generalization_paper_section_v1/analysis/plot_figures.py` | Draws generalization figures from the reconstructed statistical tables. |

</details>

<details>
<summary>Manuscript figure programs (12 files)</summary>

| File | Purpose and use |
| --- | --- |
| `reproduction/paper/scripts/rasterize_svg.mjs` | Optional Node.js + `sharp` SVG-to-PNG rasterizer used by `render_trial_0029_figure1_v5.py` when configured; otherwise Chrome is used automatically. |
| `reproduction/paper/scripts/render_data_figures_v3.py` | Draws manuscript quantitative result figures (Figs. 4, 5, 7, 8, 9 and 10) from the archived figure inputs. |
| `reproduction/paper/scripts/render_env_figure1_v2.py` | Draws the urban earthquake-rescue environment, unit types, survivor states and simulator interface (Fig. 1). |
| `reproduction/paper/scripts/render_fig8_legend_v5.py` | Draws the final cross-seed generalization stability figure with bottom-aligned legend (Fig. 11). |
| `reproduction/paper/scripts/render_graphical_abstract.py` | Draws the 5:2 Graphical Abstract (SVG, PNG at 600 dpi and editable PPTX); requires Chrome. |
| `reproduction/paper/scripts/render_multiagent_figure1.py` | Draws the six-role autonomous research collaboration schematic (Fig. 3). |
| `reproduction/paper/scripts/render_schematics_v2.py` | Renders the manuscript schematic figures (Figs. 1–3) and editable presentation outputs; requires Chrome for PNG rasterization. |
| `reproduction/paper/scripts/render_system_figure1.py` | Draws the closed-loop research framework and recorded optimization history (Fig. 2). |
| `reproduction/paper/scripts/render_trial_0029_figure1.py` | Shared SVG drawing primitives and Chrome rendering utilities for policy architecture figures. |
| `reproduction/paper/scripts/render_trial_0029_figure1_v2.py` | Earlier v4 policy schematic retained for provenance. |
| `reproduction/paper/scripts/render_trial_0029_figure1_v5.py` | Draws the final optimised `trial_0029` dispatch policy architecture (Fig. 6; SVG, 1000 dpi PNG and editable PPTX). |
| `reproduction/paper/scripts/svg_to_pptx.py` | Converts the supported manuscript SVG schematics into editable PowerPoint slides. |

</details>
