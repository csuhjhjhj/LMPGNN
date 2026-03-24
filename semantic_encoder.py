"""
Semantic Encoder Module - BGE-based semantic embedding for entities

Core innovation: Replace random initialization with LLM-generated semantic embeddings
encoded by BGE, providing meaningful priors for GNN learning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path

from config import SEMANTIC_CONFIG, CACHE_DIR

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except (ImportError, ValueError, Exception) as e:
    HAS_SENTENCE_TRANSFORMERS = False
    print(f"Warning: sentence-transformers not available: {type(e).__name__}")
    print("Install: pip install sentence-transformers")


class SemanticEncoder:
    """Encode entity text into semantic vectors using BGE embeddings.
    
    Traditional: entities have only IDs, initialized with random vectors.
    Our approach: use pretrained BGE model to encode LLM-generated descriptions
    into semantically meaningful initial representations.
    """
    
    def __init__(self, model_name: str = None, cache_dir: str = None):
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(exist_ok=True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        model_name = model_name or SEMANTIC_CONFIG.get("model_name", "BAAI/bge-small-zh-v1.5")
        
        if model_name == "random":
            print("[SemanticEncoder] Using random initialization (no semantics)")
            self.encoder = None
            self.embedding_dim = 128
        elif HAS_SENTENCE_TRANSFORMERS:
            print(f"[SemanticEncoder] Loading {model_name}...")
            self.encoder = SentenceTransformer(model_name)
            self.embedding_dim = self.encoder.get_sentence_embedding_dimension()
            print(f"[SemanticEncoder] Loaded. Embedding dim: {self.embedding_dim}")
        else:
            print("[SemanticEncoder] sentence-transformers not installed, using random init")
            self.encoder = None
            self.embedding_dim = 128
        
    def encode_entities(self, entities: List[str], 
                       entity_descriptions: Dict[str, str] = None,
                       batch_size: int = 64,
                       use_cache: bool = True) -> torch.Tensor:
        """Encode entity list into semantic vectors.
        
        Args:
            entities: list of entity names
            entity_descriptions: dict mapping entity -> LLM-generated description
            batch_size: encoding batch size
            use_cache: whether to use cached embeddings
            
        Returns:
            Tensor of shape [num_entities, embedding_dim]
        """
        suffix = "_llm" if entity_descriptions else ""
        cache_path = self.cache_dir / f"semantic_embeddings_{len(entities)}_{self.embedding_dim}{suffix}.pt"
        
        if use_cache and cache_path.exists():
            cached = torch.load(cache_path, map_location=self.device)
            if cached.shape[0] == len(entities):
                print(f"[SemanticEncoder] Loaded from cache: {cached.shape}")
                return cached.to(self.device)
        
        print(f"[SemanticEncoder] Encoding {len(entities)} entities...")
        
        if self.encoder is None:
            embeddings = torch.randn(len(entities), self.embedding_dim, device=self.device)
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        else:
            texts = []
            for entity in entities:
                if entity_descriptions and entity in entity_descriptions:
                    text = f"{entity}: {entity_descriptions[entity]}"
                else:
                    text = entity
                texts.append(text)
            
            embeddings = self.encoder.encode(
                texts, batch_size=batch_size,
                show_progress_bar=True,
                convert_to_tensor=True,
                device=self.device
            )
            embeddings = embeddings.to(self.device)
        
        if use_cache:
            torch.save(embeddings.cpu(), cache_path)
            print(f"[SemanticEncoder] Cached to {cache_path}")
            
        return embeddings.to(self.device)
    
    def encode_relations(self, relations: List[str], batch_size: int = 64) -> torch.Tensor:
        """Encode relation list into semantic vectors"""
        if self.encoder is None:
            embeddings = torch.randn(len(relations), self.embedding_dim, device=self.device)
            return embeddings / embeddings.norm(dim=1, keepdim=True)
        
        embeddings = self.encoder.encode(
            relations, batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            device=self.device
        )
        return embeddings.to(self.device)


class RelationalGraphConvSemantic(nn.Module):
    """Relation-aware Graph Convolution Layer (R-GCN) with basis decomposition"""
    
    def __init__(self, in_dim: int, out_dim: int, num_relations: int,
                 num_bases: int = None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_relations = num_relations
        self.num_bases = num_bases if num_bases else min(num_relations, 30)
        
        self.weight_bases = nn.Parameter(torch.Tensor(self.num_bases, in_dim, out_dim))
        self.weight_comps = nn.Parameter(torch.Tensor(num_relations, self.num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_bases)
        nn.init.xavier_uniform_(self.weight_comps)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_type: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        num_edges = edge_index.size(1)
        
        # Compose relation-specific weights via basis decomposition
        weight = torch.einsum('rb,bio->rio', self.weight_comps, self.weight_bases)
        
        out = torch.zeros(num_nodes, self.out_dim, device=x.device)
        
        # Memory-efficient: loop over relation types instead of batch indexing
        for r in range(self.num_relations):
            mask = edge_type == r
            if mask.sum() == 0:
                continue
            src = edge_index[0, mask]
            dst = edge_index[1, mask]
            msg = torch.matmul(x[src], weight[r])
            out.index_add_(0, dst, msg)
        
        deg = torch.zeros(num_nodes, device=x.device)
        deg.index_add_(0, edge_index[1], torch.ones(num_edges, device=x.device))
        deg = deg.clamp(min=1).unsqueeze(-1)
        out = out / deg
        
        out = out + self.self_loop(x)
        return out


class GraphAttentionLayerSemantic(nn.Module):
    """Multi-head Graph Attention Layer (GAT)"""
    
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        
        self.q_proj = nn.Linear(in_dim, out_dim)
        self.k_proj = nn.Linear(in_dim, out_dim)
        self.v_proj = nn.Linear(in_dim, out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        
        q = self.q_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(num_nodes, self.num_heads, self.head_dim)
        
        attn = (q[dst] * k[src]).sum(dim=-1) * self.scale
        attn = self._softmax_by_dst(attn, dst, num_nodes)
        attn = self.dropout(attn)
        
        msg = attn.unsqueeze(-1) * v[src]
        out = torch.zeros(num_nodes, self.num_heads, self.head_dim, device=x.device)
        out.index_add_(0, dst, msg)
        
        out = out.view(num_nodes, -1)
        out = self.out_proj(out)
        return out
    
    def _softmax_by_dst(self, attn, dst, num_nodes):
        attn_max = torch.zeros(num_nodes, attn.size(1), device=attn.device)
        attn_max.index_reduce_(0, dst, attn, 'amax', include_self=False)
        attn = attn - attn_max[dst]
        attn_exp = attn.exp()
        
        attn_sum = torch.zeros(num_nodes, attn.size(1), device=attn.device)
        attn_sum.index_add_(0, dst, attn_exp)
        attn_sum = attn_sum.clamp(min=1e-10)
        return attn_exp / attn_sum[dst]


class LMPGNN(nn.Module):
    """LMPGNN - Large Language Model Enhanced Manufacturing Process Graph Neural Network
    
    Architecture: Semantic Embedding -> Projection -> R-GCN x N -> GAT -> Output
    
    Key innovations:
    1. LLM-generated semantic descriptions as initial entity embeddings (via BGE)
    2. Hybrid R-GCN+GAT architecture for heterogeneous manufacturing KG
    3. TransE-style scoring for link prediction
    """
    
    def __init__(self, num_entities: int, num_relations: int,
                 semantic_embeddings: torch.Tensor = None,
                 relation_embeddings: torch.Tensor = None,
                 hidden_dim: int = 512,
                 num_layers: int = 2, num_heads: int = 4, 
                 num_bases: int = 30,
                 dropout: float = 0.3,
                 freeze_semantic: bool = False):
        """
        Args:
            num_entities: number of entities in KG
            num_relations: number of relation types
            semantic_embeddings: BGE-encoded LLM descriptions [num_entities, semantic_dim]
            relation_embeddings: BGE-encoded relation embeddings [num_relations, semantic_dim]
            hidden_dim: GNN hidden dimension
            num_layers: number of R-GCN layers
            num_heads: number of GAT attention heads
            num_bases: number of basis matrices for R-GCN decomposition
            dropout: dropout rate
            freeze_semantic: whether to freeze semantic embeddings during training
        """
        super().__init__()
        
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.hidden_dim = hidden_dim
        
        # Core innovation: semantic embeddings as initialization
        if semantic_embeddings is not None:
            self.semantic_dim = semantic_embeddings.size(1)
            print(f"[LMPGNN] Using LLM semantic embeddings (dim={self.semantic_dim})")
            semantic_embeddings = semantic_embeddings.clone().detach().requires_grad_(not freeze_semantic)
            self.entity_embedding = nn.Embedding.from_pretrained(
                semantic_embeddings, freeze=freeze_semantic
            )
        else:
            self.semantic_dim = 128
            print("[LMPGNN] WARNING: No semantic embeddings, using random init")
            self.entity_embedding = nn.Embedding(num_entities, self.semantic_dim)
            nn.init.xavier_uniform_(self.entity_embedding.weight)
        
        if relation_embeddings is not None:
            relation_embeddings = relation_embeddings.clone().detach().requires_grad_(not freeze_semantic)
            self.relation_embedding = nn.Embedding.from_pretrained(
                relation_embeddings, freeze=freeze_semantic
            )
        else:
            self.relation_embedding = nn.Embedding(num_relations, self.semantic_dim)
            nn.init.xavier_uniform_(self.relation_embedding.weight)
        
        self.embedding_dim = self.semantic_dim
        
        # Semantic -> structural projection
        self.semantic_proj = nn.Sequential(
            nn.Linear(self.semantic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # R-GCN layers (relation-aware message passing)
        self.rgcn_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.rgcn_layers.append(
                RelationalGraphConvSemantic(hidden_dim, hidden_dim, num_relations, num_bases)
            )
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # GAT layer (attention-based aggregation)
        self.use_gat = num_heads > 0
        if self.use_gat:
            self.gat_layer = GraphAttentionLayerSemantic(
                hidden_dim, hidden_dim, num_heads, dropout
            )
        
        # Output projection (back to semantic dim)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, self.semantic_dim),
            nn.LayerNorm(self.semantic_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor,
                node_ids: torch.Tensor = None) -> torch.Tensor:
        """Forward pass: Semantic -> Projection -> R-GCN x N -> GAT -> Output"""
        x = self.entity_embedding.weight
        x = self.semantic_proj(x)
        
        for i, rgcn in enumerate(self.rgcn_layers):
            x_new = rgcn(x, edge_index, edge_type)
            x_new = self.layer_norms[i](x_new)
            x_new = F.relu(x_new)
            x_new = self.dropout(x_new)
            x = x + x_new  # Residual connection
        
        if self.use_gat:
            x = self.gat_layer(x, edge_index)
        x = self.output_proj(x)
        
        if node_ids is not None:
            x = x[node_ids]
        return x
    
    def get_relation_embedding(self, relation_ids: torch.Tensor) -> torch.Tensor:
        return self.relation_embedding(relation_ids)
    
    def score_triple(self, head: torch.Tensor, relation: torch.Tensor,
                     tail: torch.Tensor) -> torch.Tensor:
        """TransE-style scoring: h + r ≈ t, lower distance = more plausible"""
        return -torch.norm(head + relation - tail, p=2, dim=-1)
