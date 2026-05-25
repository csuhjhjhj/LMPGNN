"""Trainable baseline models for real TKDE reproduction experiments."""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_encoder import LMPGNN


class EmbeddingModel(nn.Module):
    def __init__(self, num_entities: int, num_relations: int):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.model_config = {
            "num_entities": num_entities,
            "num_relations": num_relations,
            "model_class": self.__class__.__name__,
        }

    def forward(self, edge_index=None, edge_type=None, node_ids=None):
        x = self.entity_embedding.weight
        if node_ids is not None:
            x = x[node_ids]
        return x

    def get_relation_embedding(self, relation_ids):
        return self.relation_embedding(relation_ids)


class TransE(EmbeddingModel):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        return -torch.norm(head + relation - tail, p=2, dim=-1)


class RotatE(EmbeddingModel):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.base_dim = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim * 2)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.uniform_(self.relation_embedding.weight, -math.pi, math.pi)

    def score_triple(self, head, relation, tail):
        h_re, h_im = head[..., :self.base_dim], head[..., self.base_dim:]
        t_re, t_im = tail[..., :self.base_dim], tail[..., self.base_dim:]
        r_re, r_im = torch.cos(relation), torch.sin(relation)
        pred_re = h_re * r_re - h_im * r_im
        pred_im = h_re * r_im + h_im * r_re
        return -torch.norm(torch.cat([pred_re - t_re, pred_im - t_im], dim=-1), p=2, dim=-1)


class DistMult(EmbeddingModel):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        return torch.sum(head * relation * tail, dim=-1)


class ComplEx(EmbeddingModel):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.base_dim = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim * 2)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim * 2)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        d = self.base_dim
        h_re, h_im = head[..., :d], head[..., d:]
        r_re, r_im = relation[..., :d], relation[..., d:]
        t_re, t_im = tail[..., :d], tail[..., d:]
        return torch.sum(
            h_re * r_re * t_re
            + h_im * r_re * t_im
            + h_re * r_im * t_im
            - h_im * r_im * t_re,
            dim=-1,
        )


class ConvE(EmbeddingModel):
    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.embedding_dim = embedding_dim
        self.height = 16 if embedding_dim % 16 == 0 else 8
        self.width = embedding_dim // self.height
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn0 = nn.BatchNorm2d(1)
        self.bn1 = nn.BatchNorm2d(16)
        self.fc = nn.Linear(16 * 2 * self.height * self.width, embedding_dim)
        self.dropout = nn.Dropout(0.2)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        batch_shape = head.shape[:-1]
        head = head.reshape(-1, self.embedding_dim)
        relation = relation.reshape(-1, self.embedding_dim)
        tail = tail.reshape(-1, self.embedding_dim)
        batch = head.size(0)
        h = head.reshape(batch, 1, self.height, self.width)
        r = relation.reshape(batch, 1, self.height, self.width)
        x = torch.cat([h, r], dim=2)
        x = self.bn0(x)
        x = F.relu(self.bn1(self.conv(x)))
        x = self.dropout(x.flatten(start_dim=1))
        x = F.relu(self.fc(x))
        return torch.sum(x * tail, dim=-1).reshape(batch_shape)


class SemanticTransE(TransE):
    """TransE scorer with semantic entity initialization."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        semantic_embeddings: torch.Tensor,
        relation_embeddings: Optional[torch.Tensor] = None,
        freeze_semantic: bool = False,
    ):
        dim = semantic_embeddings.size(1)
        EmbeddingModel.__init__(self, num_entities, num_relations)
        self.entity_embedding = nn.Embedding.from_pretrained(
            semantic_embeddings.detach().clone(), freeze=freeze_semantic
        )
        if relation_embeddings is not None and relation_embeddings.size(1) == dim:
            self.relation_embedding = nn.Embedding.from_pretrained(
                relation_embeddings.detach().clone(), freeze=freeze_semantic
            )
        else:
            self.relation_embedding = nn.Embedding(num_relations, dim)
            nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        return -torch.norm(head + relation - tail, p=2, dim=-1)


class CompGCNStyle(EmbeddingModel):
    """Lightweight composition baseline without LLM semantic initialization.

    This baseline composes head and relation embeddings with a learned gate before
    scoring candidate tails. It keeps the comparison independent from the LMPGNN
    message-passing stack, instead of reusing the proposed architecture.
    """

    def __init__(self, num_entities: int, num_relations: int, embedding_dim: int = 256):
        super().__init__(num_entities, num_relations)
        self.embedding_dim = embedding_dim
        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.compose = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.gate = nn.Linear(embedding_dim * 2, embedding_dim)
        nn.init.xavier_uniform_(self.entity_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding.weight)

    def score_triple(self, head, relation, tail):
        pair = torch.cat([head, relation], dim=-1)
        composed = self.compose(pair)
        gate = torch.sigmoid(self.gate(pair))
        pred = gate * composed + (1.0 - gate) * (head + relation)
        return -torch.norm(pred - tail, p=2, dim=-1)


def make_rgcn(num_entities, num_relations, embedding_dim=256, hidden_dim=256, num_layers=2):
    return LMPGNN(
        num_entities=num_entities,
        num_relations=num_relations,
        semantic_embeddings=None,
        relation_embeddings=None,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=0,
        num_bases=30,
        dropout=0.3,
        semantic_weight=0.0,
    )


def make_compgcn_style(num_entities, num_relations, embedding_dim=256, hidden_dim=256, num_layers=2):
    return CompGCNStyle(num_entities, num_relations, hidden_dim)
