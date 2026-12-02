# Synthetic building-stock benchmarks

Code and prepared data for **Synthetic building stocks can misstate annual energy totals and their allocation across building groups**. The benchmark compares pairwise IPF, Gaussian and vine copulas, a Bayesian network, CTGAN and a tabular transformer.

The repository supports two uses: regenerating the published figures from final numerical results, and rerunning the experiments from the supplied input data. It covers the main paper and the focused supplement: continuation experiments and EPC-frequency distortions.

## Installation

Use Python 3.12 and Poetry 2:

```sh
poetry install --with dev
make test
```

The lockfile fixes the tested package versions. Experiments use CPU execution, including the neural methods. Open notebooks using this Poetry environment as the Python kernel; Jupyter and VS Code can both use it.

## Regenerate the published figures

```sh
make figures
```

This reads `results/reference/`, checks its hashes and experiment grids, and writes nine automated figures plus numerical summary tables to `outputs/figures/`. It does not fit models. The supplementary EPC-frequency table is exported as CSV and TeX. The original manuscript directories are not needed. Figure styling uses Arial; install it locally to match the typography.

Two manually assembled figure PDFs are supplied in `results/reference/manual_figures/`. See the notebook instructions below for their panel exports.

| Paper output | Source |
|---|---|
| Figure 1: concentration of energy and floor area | `framing/concentration_curves.csv` and `concentration_summary.csv` |
| Figure 2: domestic stock overview | Reference PDF; overview notebook and manual cartographic composition |
| Figure 3: floor-area–volume reconstructions | Reference PDF; results-notebook exports and manual assembly |
| Figure 4: marginal fidelity, energy errors and reshuffling | `aggregate_decomposition_paper.csv` and `framing/tail_permutation.json` |
| Figure 5: real-data aggregate comparisons | `real_aggregate_paper.csv` |
| Figure 6: energy allocated to EPC E–G | `epc_targeting_paper.csv` |
| Figure 7: tail-heaviness sweep | `student_t_nu_sweep_paper.csv` |
| Figure 8: geometric and categorical relationships | `framing/audit_scores.csv` |
| Supplementary Figures S1–S3: continuations | The three `student_t_*_continuation_paper.csv` files |
| Supplementary Table S1: EPC frequencies | `framing/joint_counts.csv` |

All numerical filenames in this table are relative to `results/reference/`. The figure functions are in `scripts/benchmark_plots.py`, `paper_reporting.py` and `framing_reporting.py`; `scripts/make_figures.py` is their common entry point. Final CSVs preserve their recorded values and metadata; their internal `pilot` profile label denotes the published experiment configuration, called `paper` in the current commands.

## Run experiments

Start with a short check of every experiment family and method:

```sh
make smoke
```

This uses small datasets, one replication per condition and one neural training epoch. It checks the workflow, not benchmark accuracy. Results go to `outputs/smoke/`.

The complete paper configuration has 10,320 method/condition/replication cases and is substantially more expensive:

```sh
make experiments
make experiments ARGS="--resume"
```

The full grid includes 20 real-data replications, 100 replications per tail-heaviness setting, 10 per sample-size continuation setting, and 20 per dimensionality or correlation setting. Neural fits use the selected 100-epoch configurations. IPF uses four bins for the domestic stock and a declared cell budget; infeasible 16-dimensional cases are recorded as skips.

Filter before launching a long run, for example:

```sh
make experiments ARGS="--dry-run"
make experiments ARGS="--experiment real_aggregate --datasets harrow --preprocessing log --runs 0 --output-dir outputs/domestic-check"
make experiments ARGS="--experiment student_t_nu_sweep --nus 2.8 --runs 0 --output-dir outputs/tail-check"
```

Available experiment names are `real_aggregate`, `student_t_nu_sweep`, `student_t_n_continuation`, `student_t_dim_continuation` and `student_t_rho_continuation`. `--methods` selects named generators. Filtering preserves the original dataset and model seeds.

The runner saves each completed case, including its status and settings. Resume requires the same configuration, inputs and code; use `--resume --retry-failed` to retry failed or timed-out cases. Choose a new output directory when changing a selection. Defaults permit four concurrent non-IPF classical fits, one IPF fit and one neural fit, with one native numerical thread per process. CTGAN column transformations stay within the fit process rather than starting a nested worker pool. Adjust `--workers`, `--ipf-workers` and `--modern-workers` for the available memory. Per-fit timeouts and IPF memory limits are recorded in the configuration and output.

After a complete paper run:

```sh
make figures ARGS="--results outputs/paper --output-dir outputs/rerun-figures"
```

Partial runs remain usable as CSVs but cannot be presented as complete paper figures. Fresh fitted stocks supply their own energy and building-group diagnostics; no historical checkpoints or replacement results are required.

## Settings and reproducibility

`config/experiments.json` defines the grids and budgets; `config/methods.json` contains the selected neural settings. The default experiment seed is 20260428. Full-stock reshuffling uses 1,000 permutations with seed 20260909.

The reference results reproduce the exact reported numerical evidence. New runs are seeded, with deterministic Bayesian-network traversal order recorded in checkpoints. Stochastic fits and numerical-library differences can still change regenerated values across environments; the reference files are never overwritten by a rerun. Runtime columns describe the original measurements and depend on hardware.

Hyperparameter tuning is optional; reproducing the benchmark uses the supplied selected parameters:

```sh
poetry run python -B scripts/tune_modern_methods.py --profile paper
```

This performs 50 trials per neural method over three tail regimes. Its objective is the mean of marginal KS error, upper-tail co-exceedance error and dimension-normalised Pearson error. The reported controlled figures separately use Spearman error. Tuning outputs go to `outputs/tuning/` and do not replace the selected configuration automatically.

## Notebooks and manually assembled figures

The seven `3DStock_*_results*.ipynb` notebooks use the fixed 3,000-record domestic slice. Run their cells in order from `notebooks/` or the repository root. They export panels to separate subdirectories of `outputs/notebooks/`, so the two GAN demonstrations cannot overwrite each other's files. Their displayed plots are retained as examples. The neural notebook settings are demonstration settings, distinct from the repeated benchmark settings.

For the reconstruction figure, use the observed volume–area panel and the corresponding `*_synth_volume_vs_area*.pdf` exports from each method notebook, then arrange and label them in a graphics editor. Keep axis limits consistent when selecting alternative exports. Both GAN notebooks are retained because they demonstrate different configurations.

`3DStock_overview.ipynb` exports observed joint distributions and maps from the supplied geometry. The published overview's perspective maps and background cartography were composed separately; their editable artwork is not supplied. The final overview PDF preserves those panels. Recreating that artwork is a manual step, not part of the automated benchmark.

## Repository contents

- `doppelgen/`: six generators and their shared numerical and plotting code.
- `experiments/`: datasets, task execution, metrics, diagnostics and checkpoints.
- `scripts/`: experiment, plotting and optional tuning entry points.
- `data/test_data/`: prepared domestic and non-domestic inputs; see `data/README.md`.
- `results/reference/`: final numerical evidence and two manual figure PDFs.
- `notebooks/`, `config/`, `tests/`: demonstrations, final settings and verification.

Generated files belong in `outputs/` and are ignored. Local manuscripts, `overleaf/` and its ZIP are also ignored and are not required to run this code. DOI registration and release licensing are separate publication steps.
