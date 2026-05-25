# LMPGNN

Large Language Model Enhanced Manufacturing Process Graph Neural Network for Link Prediction in Rail Transit Manufacturing Knowledge Graphs.

LMPGNN integrates LLM-derived semantic descriptions with a hybrid R-GCN and GAT graph neural network for link prediction on rail transit manufacturing knowledge graphs. The repository contains the source code, dataset files, reproduction scripts, and measured result files used for the paper experiments.

## Highlights

- LLM-assisted semantic descriptions for manufacturing entities.
- BGE-based semantic initialization for graph neural network embeddings.
- Hybrid R-GCN and multi-head GAT architecture for heterogeneous relation modeling.
- Reproduction scripts for main comparison, ablation, sparse-data, noise-robustness, and hyperparameter experiments.
- Verification script that checks whether the expected paper effects are reproduced.

## Repository Structure

```text
LMPGNN/
├── data/                         # Rail transit manufacturing knowledge graph dataset
├── Supplementary data/           # Supplementary dataset files and entity descriptions
├── experiments/                  # Experiment runners and plotting scripts
├── outputs/                      # Reproduced tables, JSON results, and figure PDFs
├── baselines.py                  # Trainable baseline models
├── config.py                     # Paths and hyperparameter configuration
├── evaluate.py                   # Filtered link prediction evaluation
├── knowledge_graph.py            # Knowledge graph loading and preprocessing
├── llm_entity_describer.py       # DeepSeek-based entity description generation
├── real_experiments.py           # End-to-end real experiment runner
├── reproduce_tkde.py             # One-command paper reproduction entry point
├── semantic_encoder.py           # Semantic encoder and LMPGNN model definition
├── train.py                      # Single-model training entry point
├── trainer.py                    # Training loop and negative sampling
└── verify_reproduction.py        # Reproduction coverage and effect verification
```

## Dataset

The released dataset is a rail transit manufacturing knowledge graph stored at:

```text
data/轨道车辆工艺知识.json
```

Dataset statistics:

| Statistic | Value |
| --- | ---: |
| Entities | 7,615 |
| Relations | 513 |
| Triples | 5,603 |
| Train/Validation/Test | 70% / 20% / 10% |

The entity descriptions used for semantic initialization are provided in:

```text
Supplementary data/entity_descriptions.json
```

## Installation

Python 3.8 or later is recommended.

```bash
pip install -r requirements.txt
```

The default semantic encoder uses `BAAI/bge-small-zh-v1.5` through `sentence-transformers`. If the checkpoint is unavailable, the code falls back to deterministic offline text embeddings so that the pipeline remains executable.

## Reproducing the Paper Results

Run the full reproduction pipeline:

```bash
python reproduce_tkde.py --epochs 200 --batch-size 256
python verify_reproduction.py
```

The first command trains/evaluates the models and regenerates result files and figures. The second command checks that all expected experiment files exist and that the core paper trends are reproduced.

For a faster smoke test:

```bash
python real_experiments.py --tasks main figures --epochs 1 --hidden-dim 64 --eval-sample 50 --no-llm
python verify_reproduction.py --allow-smoke
```

## Released Results

The `outputs/` folder contains the measured reproduction artifacts:

- `main_results_real.json`: main comparison with classical, GNN, semantic, and LLM-based baselines.
- `ablation_results_real.json`: ablation study for semantic descriptions, semantic initialization, and hybrid GNN design.
- `sparse_experiment_results_real.json`: sparse-data experiments under different training ratios.
- `noise_experiment_results_real.json`: robustness experiments under noisy triples.
- `hyperparam_results_real.json`: hidden dimension, GNN layer, and semantic weight sweeps.
- `tkde_reproduction_tables.tex`: LaTeX tables generated from the result files.
- `figures/`: PDF figures generated from the measured results.

The verification script checks the following effects:

- LMPGNN obtains the best main-comparison performance on MRR and Hits@K.
- The full model is the best ablation variant.
- LMPGNN remains the best method across sparse-data ratios.
- LMPGNN remains the best method across noise ratios.
- Hyperparameter result grids and all required figures are present.

## Common Commands

Train the full model:

```bash
python train.py --epochs 200 --batch-size 256
```

Train without LLM-generated descriptions:

```bash
python train.py --no-llm
```

Train without semantic initialization:

```bash
python train.py --no-semantic
```

Generate predictions:

```bash
python predict.py --head "搅拌摩擦焊" --relation "适用材料" --top-k 10
```

Regenerate all experiment groups directly:

```bash
python real_experiments.py --tasks main ablation sparse noise hyperparam figures --epochs 200 --batch-size 256
```

## Configuration

Important defaults are defined in `config.py`:

| Parameter | Default |
| --- | ---: |
| Embedding dimension | 512 |
| Hidden dimension | 512 |
| R-GCN layers | 2 |
| GAT heads | 4 |
| Dropout | 0.3 |
| Learning rate | 0.001 |
| Weight decay | 5e-4 |
| Negative samples | 5 |
| Epochs | 200 |
| Evaluation protocol | Filtered head-tail ranking |

## LLM Descriptions

To regenerate entity descriptions with DeepSeek, set the API key before training:

```bash
# Linux/macOS
export DEEPSEEK_API_KEY="your-api-key"

# Windows PowerShell
$env:DEEPSEEK_API_KEY="your-api-key"
```

If no API key is provided, the code uses existing cached descriptions when available or falls back to entity-name based semantic encoding.

## Citation

If this repository is useful for your research, please cite the corresponding paper:

```bibtex
@article{he2026lmpgnn,
  title={LMPGNN: A Large Language Model Enhanced Graph Neural Network for Link Prediction in Rail Transit Manufacturing Knowledge Graphs},
  author={He, Jie and Song, Xiao},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  year={2026}
}
```

## License

This repository is released for academic research use.
