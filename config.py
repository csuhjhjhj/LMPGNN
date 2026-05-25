"""
Configuration for LMPGNN - Large Language Model Enhanced Manufacturing Process Graph Neural Network
"""
import os
from pathlib import Path

# Path configuration
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "轨道车辆工艺知识.json"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / "cache"

# Create directories
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Knowledge Graph configuration
KG_CONFIG = {
    "min_entity_freq": 1,
    "max_relations": 500,
}

# GNN configuration (paper settings)
GNN_CONFIG = {
    "embedding_dim": 512,       # Match BGE embedding dimension
    "hidden_dim": 512,          # Hidden layer dimension
    "num_layers": 2,            # Number of R-GCN layers
    "num_heads": 4,             # GAT attention heads
    "num_bases": 30,            # R-GCN basis decomposition
    "dropout": 0.3,             # Dropout rate
    "learning_rate": 0.001,     # Learning rate
    "weight_decay": 5e-4,       # Weight decay
    "epochs": 200,              # Training epochs
    "batch_size": 256,          # Batch size
    "negative_samples": 5,      # Negative samples per positive
    "margin": 1.0,              # Margin for ranking loss
    "patience": 20,             # Early stopping patience
}

# LLM configuration (DeepSeek)
LLM_CONFIG = {
    "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),  # Set via environment variable
    "base_url": "https://api.deepseek.com/v1",
    "model_name": "deepseek-chat",
    "temperature": 0.7,
    "max_tokens": 200,
}

# Semantic encoder configuration
SEMANTIC_CONFIG = {
    "model_name": "BAAI/bge-small-zh-v1.5",  # BGE embedding model
    "batch_size": 64,
    "use_llm_descriptions": True,  # Use LLM-generated descriptions
    "fallback_embedding_dim": 512,  # Offline deterministic embedding size
}

# Evaluation configuration
EVAL_CONFIG = {
    "train_ratio": 0.7,
    "val_ratio": 0.2,
    "test_ratio": 0.1,
    "metrics": ["MRR", "Hits@1", "Hits@3", "Hits@10"],
    "seed": 42,
}
