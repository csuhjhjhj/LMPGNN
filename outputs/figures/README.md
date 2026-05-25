# Figures

This folder contains PDF figures generated from the released reproduction results.

The figures can be regenerated with:

```bash
python reproduce_tkde.py --epochs 200 --batch-size 256
```

For plotting from existing result JSON files, use:

```bash
python experiments/visualize.py --plot main sparse sparse_improve ablation ablation_drop semantic heatmap hyperparam noise --from-results
```
