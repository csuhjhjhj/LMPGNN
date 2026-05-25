"""
LMPGNN Inference Script - Link Prediction

Usage:
    python predict.py --head "搅拌摩擦焊" --relation "适用材料"  # Predict tail entity
    python predict.py --head "搅拌摩擦焊" --top-k 20            # Find all related entities
"""
import argparse
import numpy as np
import torch
from pathlib import Path

from config import MODEL_DIR, GNN_CONFIG
from knowledge_graph import ManufacturingKG
from semantic_encoder import LMPGNN


def load_model(model_dir: str, device: str = 'cpu'):
    """Load trained LMPGNN model and knowledge graph"""
    model_dir = Path(model_dir)
    
    # Load KG
    kg = ManufacturingKG()
    kg.load(str(model_dir / "knowledge_graph.pkl"))
    
    # Load embeddings
    entity_emb = np.load(str(model_dir / "entity_embeddings.npy"))
    relation_emb = np.load(str(model_dir / "relation_embeddings.npy"))
    
    # Load model
    checkpoint = torch.load(str(model_dir / "lmpgnn_model.pt"), map_location=device)
    model_config = checkpoint.get('model_config', {})
    
    semantic_emb = torch.tensor(entity_emb, dtype=torch.float32)
    rel_emb = torch.tensor(relation_emb, dtype=torch.float32)
    
    model = LMPGNN(
        num_entities=len(kg.entity2id),
        num_relations=len(kg.relation2id),
        semantic_embeddings=semantic_emb,
        relation_embeddings=rel_emb,
        hidden_dim=model_config.get('hidden_dim', GNN_CONFIG['hidden_dim']),
        num_layers=model_config.get('num_layers', GNN_CONFIG['num_layers']),
        num_heads=model_config.get('num_heads', GNN_CONFIG['num_heads']),
        num_bases=model_config.get('num_bases', GNN_CONFIG['num_bases']),
        dropout=0.0,  # No dropout during inference
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(device)
    
    edge_index = checkpoint['edge_index'].to(device)
    edge_type = checkpoint['edge_type'].to(device)
    
    return model, kg, edge_index, edge_type


def predict_tail(model, kg, edge_index, edge_type, 
                 head: str, relation: str = None, top_k: int = 10,
                 device: str = 'cpu'):
    """Predict tail entities given head (and optionally relation)"""
    if head not in kg.entity2id:
        print(f"Entity '{head}' not found in knowledge graph.")
        return []
    
    h_id = kg.entity2id[head]
    
    with torch.no_grad():
        node_emb = model(edge_index, edge_type)
        h_emb = node_emb[h_id].unsqueeze(0)
        
        if relation and relation in kg.relation2id:
            r_id = kg.relation2id[relation]
            r_emb = model.get_relation_embedding(
                torch.tensor([r_id], device=device)
            )
            scores = -torch.norm(h_emb + r_emb - node_emb, p=2, dim=-1)
        else:
            # If no specific relation, find most similar entities
            h_norm = h_emb / h_emb.norm()
            node_norm = node_emb / node_emb.norm(dim=1, keepdim=True)
            scores = torch.mm(h_norm, node_norm.t()).squeeze(0)
    
    # Get top-k predictions
    top_scores, top_indices = torch.topk(scores, min(top_k + 1, len(scores)))
    
    results = []
    for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
        entity = kg.id2entity[idx]
        if entity != head:
            results.append({
                'entity': entity,
                'score': score,
                'type': kg.entity_types.get(entity, 'General')
            })
    
    return results[:top_k]


def main():
    parser = argparse.ArgumentParser(description='LMPGNN Link Prediction')
    parser.add_argument('--model-dir', type=str, default=str(MODEL_DIR))
    parser.add_argument('--head', type=str, required=True, help='Head entity')
    parser.add_argument('--relation', type=str, default=None, help='Relation type')
    parser.add_argument('--top-k', type=int, default=10, help='Number of predictions')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("Loading model...")
    model, kg, edge_index, edge_type = load_model(args.model_dir, device)
    
    print(f"\nQuery: head='{args.head}'" + 
          (f", relation='{args.relation}'" if args.relation else ""))
    print("-" * 50)
    
    results = predict_tail(
        model, kg, edge_index, edge_type,
        head=args.head, relation=args.relation,
        top_k=args.top_k, device=device
    )
    
    if not results:
        print("No predictions found.")
        return
    
    print(f"\nTop-{args.top_k} Predictions:")
    for i, r in enumerate(results, 1):
        print(f"  {i:2d}. {r['entity']:<30s} (score: {r['score']:.4f}, type: {r['type']})")


if __name__ == "__main__":
    main()
