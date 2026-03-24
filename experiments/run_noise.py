"""
Noise Robustness Experiment
论文 Section: Cross-scenario Generalization - Data Quality Scenario

在不同噪声比例 (0%, 5%, 10%, 15%, 20%, 25%) 下评估 LMPGNN 性能。
噪声注入方式: 随机替换训练三元组的尾实体。

Usage:
    python experiments/run_noise.py
    python experiments/run_noise.py --noise-ratios 0.0 0.1 0.25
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


def inject_noise(triples, noise_ratio, num_entities, seed=42):
    """
    Inject noise by randomly replacing tail entities in a fraction of triples.
    
    Args:
        triples: list of (h, r, t) tuples
        noise_ratio: fraction of triples to corrupt (0.0 to 1.0)
        num_entities: total number of entities for random replacement
        seed: random seed
    
    Returns:
        noisy_triples: list of (h, r, t) with some tails corrupted
        n_corrupted: number of corrupted triples
    """
    rng = np.random.RandomState(seed)
    noisy_triples = list(triples)
    n_corrupt = int(len(triples) * noise_ratio)
    
    corrupt_indices = rng.choice(len(triples), n_corrupt, replace=False)
    
    for idx in corrupt_indices:
        h, r, t = noisy_triples[idx]
        # Replace tail with random entity (different from original)
        new_t = rng.randint(0, num_entities)
        while new_t == t:
            new_t = rng.randint(0, num_entities)
        noisy_triples[idx] = (h, r, new_t)
    
    return noisy_triples, n_corrupt


def run_noise_experiment(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Build KG
    kg = build_knowledge_graph(str(DATA_FILE), str(MODEL_DIR / "knowledge_graph.pkl"))
    
    # Semantic embeddings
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
    
    # Split data
    train_triples, val_triples, test_triples = split_triples(
        kg.triples, train_ratio=EVAL_CONFIG['train_ratio'],
        val_ratio=EVAL_CONFIG['val_ratio'], seed=args.seed
    )
    
    results = {}
    
    for noise_ratio in args.noise_ratios:
        print(f"\n{'='*60}")
        print(f"Noise ratio: {noise_ratio*100:.0f}%")
        print(f"{'='*60}")
        
        # Inject noise into training data
        if noise_ratio > 0:
            noisy_train, n_corrupted = inject_noise(
                train_triples, noise_ratio, len(kg.entity2id), seed=args.seed
            )
            print(f"Corrupted {n_corrupted}/{len(train_triples)} training triples")
        else:
            noisy_train = train_triples
        
        # --- LMPGNN (full) ---
        if 'lmpgnn' in args.methods:
            print(f"\n--- LMPGNN @ noise={noise_ratio*100:.0f}% ---")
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
            
            trainer = LMPGNNTrainer(model=model, train_triples=noisy_train,
                                    graph_triples=kg.triples, device=device)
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
            metrics = evaluator.evaluate(test_triples, kg.triples, filtered=True)
            evaluator.print_results(metrics)
            
            results.setdefault('lmpgnn', {})[str(noise_ratio)] = metrics
            del model, trainer, evaluator
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # --- w/o Semantic (random init) ---
        if 'no_semantic' in args.methods:
            print(f"\n--- w/o Semantic @ noise={noise_ratio*100:.0f}% ---")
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
            
            trainer = LMPGNNTrainer(model=model, train_triples=noisy_train,
                                    graph_triples=kg.triples, device=device)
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
            metrics = evaluator.evaluate(test_triples, kg.triples, filtered=True)
            evaluator.print_results(metrics)
            
            results.setdefault('no_semantic', {})[str(noise_ratio)] = metrics
            del model, trainer, evaluator
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Save results
    output_path = OUTPUT_DIR / "noise_experiment_results.json"
    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary: MRR at different noise ratios")
    print(f"{'='*60}")
    print(f"{'Method':<20}", end="")
    for nr in args.noise_ratios:
        print(f"{nr*100:>8.0f}%", end="")
    print()
    print("-" * (20 + 9 * len(args.noise_ratios)))
    
    for method_name in ['lmpgnn', 'no_semantic']:
        if method_name in results:
            print(f"{method_name:<20}", end="")
            for nr in args.noise_ratios:
                mrr = results[method_name].get(str(nr), {}).get('MRR', 0)
                print(f"{mrr:>9.4f}", end="")
            print()
    
    # Compute retention rate
    if 'lmpgnn' in results and '0.0' in results['lmpgnn']:
        base_mrr = results['lmpgnn']['0.0']['MRR']
        print(f"\nLMPGNN performance retention (vs 0% noise):")
        for nr in args.noise_ratios:
            if str(nr) in results['lmpgnn']:
                mrr = results['lmpgnn'][str(nr)]['MRR']
                retention = mrr / base_mrr * 100 if base_mrr > 0 else 0
                print(f"  {nr*100:>5.0f}% noise: MRR={mrr:.4f}, retention={retention:.1f}%")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Noise Robustness Experiment')
    parser.add_argument('--noise-ratios', nargs='+', type=float,
                        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
                        help='Noise ratios to test')
    parser.add_argument('--methods', nargs='+', type=str,
                        default=['lmpgnn', 'no_semantic'],
                        help='Methods to run')
    parser.add_argument('--epochs', type=int, default=GNN_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=GNN_CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=GNN_CONFIG['batch_size'])
    parser.add_argument('--hidden-dim', type=int, default=GNN_CONFIG['hidden_dim'])
    parser.add_argument('--no-llm', action='store_true')
    parser.add_argument('--seed', type=int, default=EVAL_CONFIG['seed'])
    args = parser.parse_args()
    
    run_noise_experiment(args)
