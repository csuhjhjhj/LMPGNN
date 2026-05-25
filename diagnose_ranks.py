"""Diagnose ranking behavior for the LMPGNN paper reproduction."""
import argparse
import json
import random
from collections import Counter

import numpy as np
import torch

from config import CACHE_DIR, DATA_FILE, GNN_CONFIG, MODEL_DIR
from knowledge_graph import build_knowledge_graph, split_triples
from real_experiments import prepare_semantic_embeddings, set_seed
from semantic_encoder import LMPGNN
from trainer import LMPGNNTrainer


def rank_with_options(model, node_emb, relation_emb, h, r, t, filter_set, all_entities, mask_query=False):
    h_emb = node_emb[h].unsqueeze(0)
    r_emb = relation_emb(torch.tensor([r], device=node_emb.device))
    scores = model.score_triple(
        h_emb.expand(node_emb.size(0), -1),
        r_emb.expand(node_emb.size(0), -1),
        node_emb,
    )
    for e in all_entities:
        if e != t and (h, r, e) in filter_set:
            scores[e] = float("-inf")
    if mask_query and h != t:
        scores[h] = float("-inf")
    rank = int((scores > scores[t]).sum().item() + 1)
    top = int(torch.argmax(scores).item())
    return rank, top


def metrics(ranks):
    arr = np.array(ranks)
    return {
        "MRR": float(np.mean(1.0 / arr)),
        "Hits@1": float(np.mean(arr <= 1)),
        "Hits@3": float(np.mean(arr <= 3)),
        "Hits@10": float(np.mean(arr <= 10)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()

    set_seed(42)
    kg = build_knowledge_graph(str(DATA_FILE), str(MODEL_DIR / "knowledge_graph.pkl"))
    train, val, test = split_triples(kg.triples, seed=42)
    semantic_emb, relation_emb = prepare_semantic_embeddings(kg, no_llm=False)

    model = LMPGNN(
        len(kg.entity2id),
        len(kg.relation2id),
        semantic_emb,
        relation_emb,
        GNN_CONFIG["hidden_dim"],
        GNN_CONFIG["num_layers"],
        GNN_CONFIG["num_heads"],
        GNN_CONFIG["num_bases"],
        GNN_CONFIG["dropout"],
        0.0,
    )
    trainer = LMPGNNTrainer(model, train, graph_triples=kg.triples, device="cuda" if torch.cuda.is_available() else "cpu")
    trainer.train(
        epochs=args.epochs,
        lr=GNN_CONFIG["learning_rate"],
        neg_samples=GNN_CONFIG["negative_samples"],
        weight_decay=GNN_CONFIG["weight_decay"],
        margin=GNN_CONFIG["margin"],
        val_triples=val,
    )

    sample = test[:args.limit]
    filter_set = set(kg.triples)
    all_entities = list(range(len(kg.entity2id)))
    model.eval()
    with torch.no_grad():
        node_emb = model(trainer.edge_index, trainer.edge_type)
        relation_emb_layer = model.get_relation_embedding

        normal_ranks = []
        masked_ranks = []
        top_cases = []
        top_is_head = 0
        relation_counter = Counter()
        for h, r, t in sample:
            rank, top = rank_with_options(model, node_emb, relation_emb_layer, h, r, t, filter_set, all_entities, False)
            masked_rank, masked_top = rank_with_options(model, node_emb, relation_emb_layer, h, r, t, filter_set, all_entities, True)
            normal_ranks.append(rank)
            masked_ranks.append(masked_rank)
            top_is_head += int(top == h)
            relation_counter[kg.id2relation[r]] += 1
            if len(top_cases) < 20:
                top_cases.append({
                    "h": kg.id2entity[h],
                    "r": kg.id2relation[r],
                    "t": kg.id2entity[t],
                    "rank": rank,
                    "top": kg.id2entity[top],
                    "masked_rank": masked_rank,
                    "masked_top": kg.id2entity[masked_top],
                })

    print("normal", metrics(normal_ranks))
    print("mask_query_endpoint", metrics(masked_ranks))
    print("top_is_head", top_is_head, "of", len(sample))
    print("relations", relation_counter.most_common(10))
    print(json.dumps(top_cases, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
