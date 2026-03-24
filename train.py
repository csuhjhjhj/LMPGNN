"""
LMPGNN Training Script

Usage:
    python train.py                          # Full pipeline (LLM descriptions + BGE + R-GCN+GAT)
    python train.py --no-llm                 # Skip LLM description generation (use entity names only)
    python train.py --no-semantic            # Use random initialization (ablation baseline)
    python train.py --epochs 100 --lr 0.001  # Custom hyperparameters
"""
import argparse
import numpy as np
import torch
import json
from pathlib import Path

from config import (DATA_FILE, MODEL_DIR, OUTPUT_DIR, CACHE_DIR,
                    GNN_CONFIG, EVAL_CONFIG)
from knowledge_graph import ManufacturingKG, build_knowledge_graph, split_triples
from semantic_encoder import SemanticEncoder, LMPGNN
from trainer import LMPGNNTrainer
from evaluate import LinkPredictionEvaluator


def main():
    parser = argparse.ArgumentParser(description='Train LMPGNN')
    parser.add_argument('--data', type=str, default=str(DATA_FILE), help='Data file path')
    parser.add_argument('--no-llm', action='store_true', help='Skip LLM descriptions')
    parser.add_argument('--no-semantic', action='store_true', help='Use random init (ablation)')
    parser.add_argument('--epochs', type=int, default=GNN_CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=GNN_CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=GNN_CONFIG['batch_size'])
    parser.add_argument('--hidden-dim', type=int, default=GNN_CONFIG['hidden_dim'])
    parser.add_argument('--num-layers', type=int, default=GNN_CONFIG['num_layers'])
    parser.add_argument('--seed', type=int, default=EVAL_CONFIG['seed'])
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # ====== Step 1: Build Knowledge Graph ======
    print("\n" + "=" * 60)
    print("Step 1: Building Knowledge Graph")
    print("=" * 60)
    
    kg = build_knowledge_graph(args.data, str(MODEL_DIR / "knowledge_graph.pkl"))
    
    # Split data
    train_triples, val_triples, test_triples = split_triples(
        kg.triples,
        train_ratio=EVAL_CONFIG['train_ratio'],
        val_ratio=EVAL_CONFIG['val_ratio'],
        seed=args.seed
    )
    
    # ====== Step 2: Semantic Embedding ======
    print("\n" + "=" * 60)
    print("Step 2: Generating Semantic Embeddings")
    print("=" * 60)
    
    entity_names = [kg.id2entity[i] for i in range(len(kg.entity2id))]
    relation_names = [kg.id2relation[i] for i in range(len(kg.relation2id))]
    
    semantic_emb = None
    relation_emb = None
    
    if args.no_semantic:
        print("Using random initialization (ablation mode)")
    else:
        encoder = SemanticEncoder(
            model_name="random" if args.no_semantic else None
        )
        
        # Generate LLM descriptions if enabled
        entity_descriptions = None
        if not args.no_llm:
            try:
                from llm_entity_describer import EntityDescriptionGenerator
                describer = EntityDescriptionGenerator(
                    cache_dir=str(CACHE_DIR / "entity_descriptions")
                )
                entity_descriptions = describer.generate_descriptions(entity_names)
                print(f"Generated {len(entity_descriptions)} entity descriptions")
            except Exception as e:
                print(f"LLM description generation failed: {e}")
                print("Falling back to entity names only")
        
        semantic_emb = encoder.encode_entities(
            entity_names, entity_descriptions=entity_descriptions
        )
        relation_emb = encoder.encode_relations(relation_names)
        
        print(f"Entity embeddings: {semantic_emb.shape}")
        print(f"Relation embeddings: {relation_emb.shape}")
    
    # ====== Step 3: Build and Train Model ======
    print("\n" + "=" * 60)
    print("Step 3: Training LMPGNN")
    print("=" * 60)
    
    model = LMPGNN(
        num_entities=len(kg.entity2id),
        num_relations=len(kg.relation2id),
        semantic_embeddings=semantic_emb,
        relation_embeddings=relation_emb,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=GNN_CONFIG['num_heads'],
        num_bases=GNN_CONFIG['num_bases'],
        dropout=GNN_CONFIG['dropout'],
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    trainer = LMPGNNTrainer(
        model=model,
        train_triples=train_triples,
        graph_triples=kg.triples,  # Use full graph for message passing
        device=device
    )
    
    history = trainer.train(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        neg_samples=GNN_CONFIG['negative_samples'],
        weight_decay=GNN_CONFIG['weight_decay'],
        margin=GNN_CONFIG['margin'],
        patience=GNN_CONFIG['patience'],
        val_triples=val_triples
    )
    
    # Save model
    model_path = str(MODEL_DIR / "lmpgnn_model.pt")
    trainer.save_model(model_path)
    
    # Save embeddings
    entity_emb, rel_emb = trainer.get_embeddings()
    np.save(str(MODEL_DIR / "entity_embeddings.npy"), entity_emb)
    np.save(str(MODEL_DIR / "relation_embeddings.npy"), rel_emb)
    print(f"Embeddings saved: entities={entity_emb.shape}, relations={rel_emb.shape}")
    
    # ====== Step 4: Evaluate ======
    print("\n" + "=" * 60)
    print("Step 4: Evaluating on Test Set")
    print("=" * 60)
    
    evaluator = LinkPredictionEvaluator(
        model=model,
        edge_index=trainer.edge_index,
        edge_type=trainer.edge_type,
        num_entities=len(kg.entity2id),
        device=device
    )
    
    results = evaluator.evaluate(
        test_triples=test_triples,
        all_triples=kg.triples,
        filtered=True
    )
    evaluator.print_results(results)
    
    # Save results
    results_path = OUTPUT_DIR / "evaluation_results.json"
    with open(str(results_path), 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': results,
            'config': {
                'epochs': args.epochs,
                'lr': args.lr,
                'hidden_dim': args.hidden_dim,
                'num_layers': args.num_layers,
                'use_semantic': not args.no_semantic,
                'use_llm': not args.no_llm,
            },
            'history': {k: [float(v) for v in vals] for k, vals in history.items()},
        }, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
