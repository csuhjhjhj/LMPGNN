# LMPGNN

**Large Language Model Enhanced Manufacturing Process Graph Neural Network for Link Prediction in Rail Transit Manufacturing Knowledge Graphs**

## Overview

LMPGNN is a framework that integrates Large Language Models (LLMs) with Graph Neural Networks (GNNs) for link prediction in manufacturing knowledge graphs. The key idea is to use LLM-generated semantic descriptions as initial entity representations, combined with a hybrid R-GCN+GAT architecture for structural learning.

### Key Innovations

1. **LLM-Driven Semantic Injection**: Uses DeepSeek LLM to generate rich technical descriptions for manufacturing entities, encoded via BGE embeddings as initial node representations. This provides meaningful domain knowledge that random initialization lacks.

2. **Hybrid R-GCN+GAT Architecture**: Combines Relational Graph Convolutional Networks (R-GCN) for relation-specific message passing with Graph Attention Networks (GAT) for learning neighbor importance, specifically designed for heterogeneous manufacturing knowledge graphs.

3. **Strong Data Sparsity Resistance**: Semantic initialization is particularly beneficial in data-sparse industrial scenarios, providing consistent improvements when training data is limited.

## Architecture

```
Entity → [DeepSeek LLM] → Description → [BGE Encoder] → Semantic Embedding
                                                              ↓
                                                     [Projection Layer]
                                                              ↓
                                                    [R-GCN Layer 1] (+ residual)
                                                              ↓
                                                    [R-GCN Layer 2] (+ residual)
                                                              ↓
                                                     [Multi-head GAT]
                                                              ↓
                                                    [Output Projection]
                                                              ↓
                                                   Entity Embeddings → Link Prediction (TransE scoring)
```

## Project Structure

```
LMPGNN/
├── config.py               # Configuration (hyperparameters, paths)
├── knowledge_graph.py      # Knowledge graph construction from JSON triples
├── llm_entity_describer.py # LLM-based entity description generation (DeepSeek API)
├── semantic_encoder.py     # BGE semantic encoding + LMPGNN model definition
├── trainer.py              # Training loop with negative sampling and early stopping
├── evaluate.py             # Link prediction evaluation (MRR, Hits@K)
├── train.py                # Main training script
├── predict.py              # Inference script for link prediction
├── requirements.txt        # Python dependencies
├── data/
│   └── 轨道车辆工艺知识_纯净版.json  # Rail transit manufacturing KG data
├── models/                 # Saved models and embeddings
├── cache/                  # Cached LLM descriptions and embeddings
└── outputs/                # Evaluation results
```

## Dataset

The dataset is a real-world rail transit manufacturing knowledge graph:

| Statistic | Value |
|-----------|-------|
| Entities | 7,615 |
| Relations | 513 |
| Triples | 5,603 |
| Train/Val/Test | 70%/20%/10% |

Entity types include: Process Methods, Materials, Equipment, Components, Properties, and Application Scenarios.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set DeepSeek API Key (for LLM descriptions)

```bash
# Linux/Mac
export DEEPSEEK_API_KEY="your-api-key-here"

# Windows
set DEEPSEEK_API_KEY=your-api-key-here
```

### 3. Train LMPGNN

```bash
# Full pipeline (LLM descriptions + BGE encoding + R-GCN+GAT)
python train.py

# Without LLM descriptions (use entity names only for BGE encoding)
python train.py --no-llm

# Random initialization baseline (ablation)
python train.py --no-semantic

# Custom hyperparameters
python train.py --epochs 200 --lr 0.001 --hidden-dim 512 --num-layers 2
```

### 4. Run Predictions

```bash
# Predict tail entity given head and relation
python predict.py --head "搅拌摩擦焊" --relation "适用材料"

# Find top-20 related entities
python predict.py --head "搅拌摩擦焊" --top-k 20
```

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Embedding dim | 512 | Matches BGE output dimension |
| Hidden dim | 512 | GNN hidden layer dimension |
| R-GCN layers | 2 | Number of relation-aware conv layers |
| GAT heads | 4 | Number of attention heads |
| R-GCN bases | 30 | Basis decomposition matrices |
| Dropout | 0.3 | Applied after each GNN layer |
| Learning rate | 0.001 | Adam optimizer |
| Weight decay | 5e-4 | L2 regularization |
| Margin | 1.0 | Margin ranking loss |
| Negative samples | 5 | Per positive triple |
| Epochs | 200 | With early stopping (patience=20) |

## Requirements

- Python >= 3.8
- PyTorch >= 2.0
- sentence-transformers >= 2.2
- networkx >= 3.0
- NVIDIA GPU recommended (tested on RTX 4080)

## Citation

If you use this code, please cite:

```bibtex
@article{he2025lmpgnn,
  title={LMPGNN: A Large Language Model Enhanced Graph Neural Network for Link Prediction in Rail Transit Manufacturing Knowledge Graphs},
  author={He, Jie and Song, Xiao},
  journal={Expert Systems with Applications},
  year={2025}
}
```

## License

This project is for academic research purposes.
