"""
Hyperparameter Sensitivity Analysis
论文 Section: Hyperparameter Analysis

扫描三个关键超参数:
  1. Hidden dimension: [128, 256, 512, 768, 1024]
  2. Number of GNN layers: [1, 2, 3, 4]
  3. Semantic weight (dropout proxy): [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]

Usage:
    python experiments/run_hyperparam.py
    python experiments/run_hyperparam.py --sweep hidden_dim
    python experiments/run_hyperparam.py --sweep num_layers
    python experiments/run_hyperparam.py --sweep dropout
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


def train_and_eval(model, train_triples, val_triples, test_triples,
                   all_triples, num_entities, device, args):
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


def run_hyperparam(args):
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
    
    # Semantic embeddings
    entity_names = [kg.id2entity[i] for i in range(num_entities)]
    relation_names = [kg.id2relation[i] for i in range(num_relations)]
    
    encoder = SemanticEncoder()
    entity_descriptions = None
    try:
        from llm_entity_describer import EntityDescriptionGenerator
        describer = EntityDescriptionGenerator(
            cache_dir=str(CACHE_DIR / "entity_descriptions")
        )
        entity_descriptions = describer.generate_descriptions(entity_names)
    except Exception as e:
        print(f"LLM descriptions unavailable: {e}")
    
    semantic_emb = encoder.encode_entities(entity_names, entity_descriptions=entity_descriptions)
    relation_emb = encoder.encode_relations(relation_names)
    
    all_results = {}
    
    sweeps = args.sweep if args.sweep else ['hidden_dim', 'num_layers', 'dropout']
    
    for sweep_param in sweeps:
        print(f"\n{'#'*60}")
        print(f"Sweeping: {sweep_param}")
        print(f"{'#'*60}")
        
        if sweep_param == 'hidden_dim':
            values = [128, 256, 512, 768, 1024]
        elif sweep_param == 'num_layers':
            values = [1, 2, 3, 4]
        elif sweep_param == 'dropout':
            values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
        else:
            print(f"Unknown sweep param: {sweep_param}")
            continue
        
        sweep_results = {}
        
        for val in values:
            print(f"\n{'='*60}")
            print(f"{sweep_param} = {val}")
            print(f"{'='*60}")
            
            # Set hyperparams (use defaults for non-swept params)
            hidden_dim = val if sweep_param == 'hidden_dim' else args.hidden_dim
            num_layers = val if sweep_param == 'num_layers' else GNN_CONFIG['num_layers']
            dropout = val if sweep_param == 'dropout' else GNN_CONFIG['dropout']
            
            torch.manual_seed(args.seed)
            model = LMPGNN(
                num_entities=num_entities,
                num_relations=num_relations,
                semantic_embeddings=semantic_emb,
                relation_embeddings=relation_emb,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                num_heads=GNN_CONFIG['num_heads'],
                num_bases=GNN_CONFIG['num_bases'],
                dropout=dropout,
            )
            
            metrics = train_and_eval(
                model, train_triples, val_triples, test_triples,
                kg.triples, num_entities, device, args
            )
            
            sweep_results[str(val)] = metrics
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        all_results[sweep_param] = sweep_results
        
        # Print sweep summary
        print(f"\n--- {sweep_param} sweep summary ---")
        print(f"{'Value':<12} {'MRR':>8} {'Hits@1':>8} {'Hits@3':>8} {'Hits@10':>8}")
        print("-" * 48)
        for val in values:
            m = sweep_results[str(val)]
            print(f"{val:<12} {m['MRR']:>8.4f} {m['Hits@1']:>8.4f} {m['Hits@3']:>8.4f} {m['Hits@10']:>8.4f}")
    
    # Save all results
    output_path = OUTPUT_DIR / "hyperparam_results.json"
    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll results saved to {output_path}")
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Hyperparameter Analysis')
    parser.add_argument('--sweep', nargs='+', type=str, default=None,
                        choices=['hidden_dim', 'num_layers', 'dropout'],
                        help='Which params to sweep (default: all)')
    parser.add_argument('--epochs', type=int, default=GNN_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=GNN_CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=GNN_CONFIG['batch_size'])
    parser.add_argument('--hidden-dim', type=int, default=GNN_CONFIG['hidden_dim'])
    parser.add_argument('--seed', type=int, default=EVAL_CONFIG['seed'])
    args = parser.parse_args()
    
    run_hyperparam(args)
