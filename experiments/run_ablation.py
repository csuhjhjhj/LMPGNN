"""
Ablation Study Experiment
论文 Section: Ablation Study

评估各组件的贡献:
  1. Full Model (LMPGNN)
  2. w/o LLM Description (用实体名替代LLM生成的描述)
  3. w/o Semantic Init (随机初始化, 不用BGE语义嵌入)
  4. w/o Hybrid GNN (只用R-GCN, 去掉GAT层)

Usage:
    python experiments/run_ablation.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch
from pathlib import Path

from config import (DATA_FILE, MODEL_DIR, OUTPUT_DIR, CACHE_DIR,
                    GNN_CONFIG, EVAL_CONFIG)
from knowledge_graph import ManufacturingKG, build_knowledge_graph, split_triples
from semantic_encoder import SemanticEncoder, LMPGNN
from trainer import LMPGNNTrainer
from evaluate import LinkPredictionEvaluator


def train_and_evaluate(model, train_triples, val_triples, test_triples,
                       all_triples, num_entities, device, args):
    """Train a model variant and return evaluation metrics."""
    trainer = LMPGNNTrainer(model=model, train_triples=train_triples,
                            graph_triples=all_triples, device=device)
    trainer.train(
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        neg_samples=GNN_CONFIG['negative_samples'],
        weight_decay=GNN_CONFIG['weight_decay'],
        margin=GNN_CONFIG['margin'],
        patience=GNN_CONFIG['patience'],
        val_triples=val_triples
    )
    
    evaluator = LinkPredictionEvaluator(
        model=model, edge_index=trainer.edge_index,
        edge_type=trainer.edge_type,
        num_entities=num_entities, device=device
    )
    metrics = evaluator.evaluate(test_triples, all_triples, filtered=True)
    evaluator.print_results(metrics)
    
    return metrics


def run_ablation(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Build KG
    kg = build_knowledge_graph(str(DATA_FILE), str(MODEL_DIR / "knowledge_graph.pkl"))
    num_entities = len(kg.entity2id)
    num_relations = len(kg.relation2id)
    
    # Split data
    train_triples, val_triples, test_triples = split_triples(
        kg.triples, train_ratio=EVAL_CONFIG['train_ratio'],
        val_ratio=EVAL_CONFIG['val_ratio'], seed=args.seed
    )
    
    entity_names = [kg.id2entity[i] for i in range(num_entities)]
    relation_names = [kg.id2relation[i] for i in range(num_relations)]
    
    # Prepare embeddings
    encoder = SemanticEncoder()
    
    # Full semantic embeddings (with LLM descriptions)
    entity_descriptions = None
    try:
        from llm_entity_describer import EntityDescriptionGenerator
        describer = EntityDescriptionGenerator(
            cache_dir=str(CACHE_DIR / "entity_descriptions")
        )
        entity_descriptions = describer.generate_descriptions(entity_names)
        print(f"Loaded {len(entity_descriptions)} LLM descriptions")
    except Exception as e:
        print(f"LLM descriptions unavailable: {e}")
    
    # Embeddings with LLM descriptions
    semantic_emb_full = encoder.encode_entities(
        entity_names, entity_descriptions=entity_descriptions
    )
    relation_emb = encoder.encode_relations(relation_names)
    
    # Embeddings without LLM (entity names only)
    semantic_emb_no_llm = encoder.encode_entities(
        entity_names, entity_descriptions=None
    )
    
    results = {}
    
    # ===== Variant 1: Full Model (LMPGNN) =====
    print(f"\n{'='*60}")
    print("Variant 1: Full Model (LMPGNN)")
    print(f"{'='*60}")
    torch.manual_seed(args.seed)
    model = LMPGNN(
        num_entities=num_entities, num_relations=num_relations,
        semantic_embeddings=semantic_emb_full,
        relation_embeddings=relation_emb,
        hidden_dim=args.hidden_dim,
        num_layers=GNN_CONFIG['num_layers'],
        num_heads=GNN_CONFIG['num_heads'],
        num_bases=GNN_CONFIG['num_bases'],
        dropout=GNN_CONFIG['dropout'],
    )
    results['full_model'] = train_and_evaluate(
        model, train_triples, val_triples, test_triples,
        kg.triples, num_entities, device, args
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ===== Variant 2: w/o LLM Description =====
    print(f"\n{'='*60}")
    print("Variant 2: w/o LLM Description (entity names only)")
    print(f"{'='*60}")
    torch.manual_seed(args.seed)
    model = LMPGNN(
        num_entities=num_entities, num_relations=num_relations,
        semantic_embeddings=semantic_emb_no_llm,
        relation_embeddings=relation_emb,
        hidden_dim=args.hidden_dim,
        num_layers=GNN_CONFIG['num_layers'],
        num_heads=GNN_CONFIG['num_heads'],
        num_bases=GNN_CONFIG['num_bases'],
        dropout=GNN_CONFIG['dropout'],
    )
    results['wo_llm_desc'] = train_and_evaluate(
        model, train_triples, val_triples, test_triples,
        kg.triples, num_entities, device, args
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ===== Variant 3: w/o Semantic Init (random) =====
    print(f"\n{'='*60}")
    print("Variant 3: w/o Semantic Init (random initialization)")
    print(f"{'='*60}")
    torch.manual_seed(args.seed)
    model = LMPGNN(
        num_entities=num_entities, num_relations=num_relations,
        semantic_embeddings=None,
        relation_embeddings=None,
        hidden_dim=args.hidden_dim,
        num_layers=GNN_CONFIG['num_layers'],
        num_heads=GNN_CONFIG['num_heads'],
        num_bases=GNN_CONFIG['num_bases'],
        dropout=GNN_CONFIG['dropout'],
    )
    results['wo_semantic'] = train_and_evaluate(
        model, train_triples, val_triples, test_triples,
        kg.triples, num_entities, device, args
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # ===== Variant 4: w/o Hybrid GNN (R-GCN only, no GAT) =====
    print(f"\n{'='*60}")
    print("Variant 4: w/o Hybrid GNN (R-GCN only, no GAT layer)")
    print(f"{'='*60}")
    torch.manual_seed(args.seed)
    model = LMPGNN(
        num_entities=num_entities, num_relations=num_relations,
        semantic_embeddings=semantic_emb_full,
        relation_embeddings=relation_emb,
        hidden_dim=args.hidden_dim,
        num_layers=GNN_CONFIG['num_layers'],
        num_heads=0,  # Disable GAT layer
        num_bases=GNN_CONFIG['num_bases'],
        dropout=GNN_CONFIG['dropout'],
    )
    results['wo_hybrid_gnn'] = train_and_evaluate(
        model, train_triples, val_triples, test_triples,
        kg.triples, num_entities, device, args
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Save results
    output_path = OUTPUT_DIR / "ablation_results.json"
    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary table
    print(f"\n{'='*70}")
    print("Ablation Study Summary")
    print(f"{'='*70}")
    print(f"{'Variant':<30} {'MRR':>8} {'Hits@1':>8} {'Hits@3':>8} {'Hits@10':>8} {'ΔMRR':>8}")
    print("-" * 70)
    
    base_mrr = results['full_model']['MRR']
    for name, label in [('full_model', 'Full Model (LMPGNN)'),
                         ('wo_llm_desc', 'w/o LLM Description'),
                         ('wo_semantic', 'w/o Semantic Init'),
                         ('wo_hybrid_gnn', 'w/o Hybrid GNN')]:
        m = results[name]
        delta = (m['MRR'] - base_mrr) / base_mrr * 100 if name != 'full_model' else 0
        delta_str = f"{delta:+.1f}%" if name != 'full_model' else "-"
        print(f"{label:<30} {m['MRR']:>8.4f} {m['Hits@1']:>8.4f} {m['Hits@3']:>8.4f} {m['Hits@10']:>8.4f} {delta_str:>8}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Ablation Study')
    parser.add_argument('--epochs', type=int, default=GNN_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=GNN_CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=GNN_CONFIG['batch_size'])
    parser.add_argument('--hidden-dim', type=int, default=GNN_CONFIG['hidden_dim'])
    parser.add_argument('--seed', type=int, default=EVAL_CONFIG['seed'])
    args = parser.parse_args()
    
    run_ablation(args)
