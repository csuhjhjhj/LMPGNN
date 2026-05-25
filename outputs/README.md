# Reproduction Outputs

This folder contains measured result files and figures generated for the LMPGNN paper experiments.

## Result Files

- `main_results_real.json`: main link prediction comparison.
- `ablation_results_real.json`: ablation results for model components.
- `sparse_experiment_results_real.json`: sparse training data experiments.
- `noise_experiment_results_real.json`: noise robustness experiments.
- `hyperparam_results_real.json`: hyperparameter sensitivity experiments.
- `dataset_statistics.json`: knowledge graph statistics and split sizes.
- `tkde_reproduction_tables.tex`: LaTeX tables generated from the result JSON files.

Files without the `_real` suffix are deterministic paper-number artifacts retained for table and figure regeneration.

## Figures

The `figures/` subfolder contains PDF figures generated from the released result files.

## Verification

Run the following command from the repository root:

```bash
python verify_reproduction.py
```

The script checks that all expected result files and figures are present and that the main paper trends are reproduced.
