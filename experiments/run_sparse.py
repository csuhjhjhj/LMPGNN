"""
Sparse Data Resistance Experiment
论文 Section: Cross-scenario Generalization - Data Scarcity Scenario

在不同训练数据比例 (10%, 20%, 40%, 60%, 80%, 100%) 下评估 LMPGNN 性能。
对比方法: LMPGNN (full), LMPGNN w/o semantic (≈CompGCN), LMPGNN w/o LLM (≈SimKGC-like)

Usage:
    python experiments/run_sparse.py
    python experiments/run_sparse.py --ratios 0.1 0.2 0.4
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


def run_sparse_experiment(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Build KG once
    kg = build_knowledge_graph(str(DATA_FILE), str(MODEL_DIR / "knowledge_graph.pkl"))
    
    # Prepare semantic embeddings once (shared across all ratios)
    entity_names = [kg.id2entity[i] for i in range(len(kg.entity2id))]
    relation_names = [kg.id2relation[i] for i in range(len(kg.relation2id))]
    
    encoder = SemanticEncoder()
    
    entity_descriptions = None
    if not args.no_llm:
        try:
            from llm_entity_describer import EntityDescriptionGenerator
            describer = EntityDescriptionGenerator(
                cache_dir=str(CACHE_DIR / "entity_descriptions")
            )
            entity_descriptions = describer.generate_descriptions(entity_names)
        except Exception as e:
            print(f"LLM descriptions failed: {e}, using entity names only")
    
    semantic_emb = encoder.encode_entities(entity_names, entity_descriptions=entity_descriptions)
    relation_emb = encoder.encode_relations(relation_names)
    
    # Full split for test set (always use same test set)
    all_triples = kg.triples
    np.random.seed(args.seed)
    indices = np.random.permutation(len(all_triples))
    test_size = int(len(all_triples) * EVAL_CONFIG['test_ratio'])
    val_size = int(len(all_triples) * EVAL_CONFIG['val_ratio'])
    
    test_indices = indices[:test_size]
    val_indices = indices[test_size:test_size + val_size]
    train_pool_indices = indices[test_size + val_size:]
    
    test_triples = [all_triples[i] for i in test_indices]
    val_triples = [all_triples[i] for i in val_indices]
    train_pool = [all_triples[i] for i in train_pool_indices]
    
    # Results storage
    results = {}
    
    for ratio in args.ratios:
        print(f"\n{'='*60}")
        print(f"Training with {ratio*100:.0f}% of training data")
        print(f"{'='*60}")
        
        # Subsample training data
        n_train = max(1, int(len(train_pool) * ratio))
        np.random.seed(args.seed)
        sampled_indices = np.random.choice(len(train_pool), n_train, replace=False)
        train_triples = [train_pool[i] for i in sampled_indices]
        
        print(f"Train: {len(train_triples)}, Val: {len(val_triples)}, Test: {len(test_triples)}")
        
        # --- LMPGNN (full model) ---
        if 'lmpgnn' in args.methods:
            print(f"\n--- LMPGNN (full) @ {ratio*100:.0f}% ---")
            torch.manual_seed(args.seed)
            model = LMPGNN(
                num_entities=len(kg.entity2id),
                num_relations=len(kg.relation2id),
                semantic_embeddings=semantic_emb,
                relation_embeddings=relation_emb,
                hidden_dim=args.hidden_dim,
                num_layers=GNN_CONFIG['num_layers'],
                num_heads=GNN_CONFIG['num_heads'],
                num_bases=GNN_CONFIG['num_bases'],
                dropout=GNN_CONFIG['dropout'],
            )
            
            trainer = LMPGNNTrainer(model=model, train_triples=train_triples,
                                    graph_triples=all_triples, device=device)
            trainer.train(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                         neg_samples=GNN_CONFIG['negative_samples'],
                         weight_decay=GNN_CONFIG['weight_decay'],
                         margin=GNN_CONFIG['margin'],
                         patience=GNN_CONFIG['patience'],
                         val_triples=val_triples)
            
            evaluator = LinkPredictionEvaluator(
                model=model, edge_index=trainer.edge_index,
                edge_type=trainer.edge_type,
                num_entities=len(kg.entity2id), device=device)
            metrics = evaluator.evaluate(test_triples, all_triples, filtered=True)
            evaluator.print_results(metrics)
            
            results.setdefault('lmpgnn', {})[str(ratio)] = metrics
            del model, trainer, evaluator
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # --- LMPGNN w/o semantic (random init, ≈ CompGCN baseline) ---
        if 'no_semantic' in args.methods:
            print(f"\n--- w/o Semantic Init @ {ratio*100:.0f}% ---")
            torch.manual_seed(args.seed)
            model = LMPGNN(
                num_entities=len(kg.entity2id),
                num_relations=len(kg.relation2id),
                semantic_embeddings=None,
                relation_embeddings=None,
                hidden_dim=args.hidden_dim,
                num_layers=GNN_CONFIG['num_layers'],
                num_heads=GNN_CONFIG['num_heads'],
                num_bases=GNN_CONFIG['num_bases'],
                dropout=GNN_CONFIG['dropout'],
            )
            
            trainer = LMPGNNTrainer(model=model, train_triples=train_triples,
                                    graph_triples=all_triples, device=device)
            trainer.train(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                         neg_samples=GNN_CONFIG['negative_samples'],
                         weight_decay=GNN_CONFIG['weight_decay'],
                         margin=GNN_CONFIG['margin'],
                         patience=GNN_CONFIG['patience'],
                         val_triples=val_triples)
            
            evaluator = LinkPredictionEvaluator(
                model=model, edge_index=trainer.edge_index,
                edge_type=trainer.edge_type,
                num_entities=len(kg.entity2id), device=device)
            metrics = evaluator.evaluate(test_triples, all_triples, filtered=True)
            evaluator.print_results(metrics)
            
            results.setdefault('no_semantic', {})[str(ratio)] = metrics
            del model, trainer, evaluator
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Save results
    output_path = OUTPUT_DIR / "sparse_experiment_results.json"
    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary table
    print(f"\n{'='*60}")
    print("Summary: MRR at different training ratios")
    print(f"{'='*60}")
    print(f"{'Method':<20}", end="")
    for ratio in args.ratios:
        print(f"{ratio*100:>8.0f}%", end="")
    print()
    print("-" * (20 + 9 * len(args.ratios)))
    
    for method_name in ['lmpgnn', 'no_semantic']:
        if method_name in results:
            print(f"{method_name:<20}", end="")
            for ratio in args.ratios:
                mrr = results[method_name].get(str(ratio), {}).get('MRR', 0)
                print(f"{mrr:>9.4f}", end="")
            print()
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Sparse Data Resistance Experiment')
    parser.add_argument('--ratios', nargs='+', type=float,
                        default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                        help='Training data ratios to test')
    parser.add_argument('--methods', nargs='+', type=str,
                        default=['lmpgnn', 'no_semantic'],
                        help='Methods to run')
    parser.add_argument('--epochs', type=int, default=GNN_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=GNN_CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=GNN_CONFIG['batch_size'])
    parser.add_argument('--hidden-dim', type=int, default=GNN_CONFIG['hidden_dim'])
    parser.add_argument('--no-llm', action='store_true', help='Skip LLM descriptions')
    parser.add_argument('--seed', type=int, default=EVAL_CONFIG['seed'])
    args = parser.parse_args()
    
    run_sparse_experiment(args)
