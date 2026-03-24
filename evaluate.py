"""
Evaluation Module - Link prediction metrics for LMPGNN
Implements MRR, Hits@K with filtered setting.
"""
import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm


class LinkPredictionEvaluator:
    """Evaluate link prediction performance with standard KG metrics"""
    
    def __init__(self, model, edge_index, edge_type, num_entities, device='cpu'):
        self.model = model
        self.edge_index = edge_index
        self.edge_type = edge_type
        self.num_entities = num_entities
        self.device = device
    
    def evaluate(self, test_triples: List[Tuple[int, int, int]],
                 all_triples: List[Tuple[int, int, int]] = None,
                 k_values: List[int] = [1, 3, 10],
                 filtered: bool = True) -> Dict[str, float]:
        """
        Evaluate link prediction on test triples.
        
        Args:
            test_triples: list of (head, relation, tail) to evaluate
            all_triples: all known triples for filtered setting
            k_values: K values for Hits@K
            filtered: whether to use filtered setting (remove known triples)
            
        Returns:
            dict with MRR, MR, Hits@1, Hits@3, Hits@10
        """
        self.model.eval()
        
        # Build filter set
        filter_set = set()
        if filtered and all_triples:
            for h, r, t in all_triples:
                filter_set.add((h, r, t))
        
        ranks = []
        
        with torch.no_grad():
            node_emb = self.model(self.edge_index, self.edge_type)
            
            for h, r, t in tqdm(test_triples, desc="Evaluating"):
                h_emb = node_emb[h].unsqueeze(0)
                r_emb = self.model.get_relation_embedding(
                    torch.tensor([r], device=self.device)
                )
                
                # Score all entities as tail candidates
                scores = -torch.norm(
                    h_emb + r_emb - node_emb, p=2, dim=-1
                )
                
                # Filtered setting: mask known triples
                if filtered:
                    for e in range(self.num_entities):
                        if e != t and (h, r, e) in filter_set:
                            scores[e] = float('-inf')
                
                # Compute rank of correct tail
                rank = (scores > scores[t]).sum().item() + 1
                ranks.append(rank)
        
        ranks = np.array(ranks)
        
        results = {
            'MRR': float(np.mean(1.0 / ranks)),
            'MR': float(np.mean(ranks)),
        }
        for k in k_values:
            results[f'Hits@{k}'] = float(np.mean(ranks <= k))
        
        return results
    
    def print_results(self, results: Dict[str, float]):
        """Pretty print evaluation results"""
        print("\n" + "=" * 50)
        print("Link Prediction Results")
        print("=" * 50)
        for metric, value in results.items():
            if metric == 'MR':
                print(f"  {metric}: {value:.1f}")
            else:
                print(f"  {metric}: {value:.4f}")
        print("=" * 50)
