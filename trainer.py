"""
LMPGNN Training Module
Handles data loading, negative sampling, and margin-based training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Dict
from tqdm import tqdm
import random

from config import GNN_CONFIG


class TripletDataset(Dataset):
    """Dataset for knowledge graph triples with negative sampling"""
    
    def __init__(self, triples: List[Tuple[int, int, int]], 
                 num_entities: int, num_neg_samples: int = 5):
        self.triples = triples
        self.num_entities = num_entities
        self.num_neg_samples = num_neg_samples
        self.positive_set = set((h, r, t) for h, r, t in triples)
        
    def __len__(self):
        return len(self.triples)
    
    def __getitem__(self, idx):
        h, r, t = self.triples[idx]
        neg_tails = []
        while len(neg_tails) < self.num_neg_samples:
            neg_t = random.randint(0, self.num_entities - 1)
            if (h, r, neg_t) not in self.positive_set:
                neg_tails.append(neg_t)
        return {'head': h, 'relation': r, 'tail': t, 'neg_tails': neg_tails}


def collate_fn(batch):
    return {
        'head': torch.tensor([item['head'] for item in batch]),
        'relation': torch.tensor([item['relation'] for item in batch]),
        'tail': torch.tensor([item['tail'] for item in batch]),
        'neg_tails': torch.tensor([item['neg_tails'] for item in batch]),
    }


class LMPGNNTrainer:
    """Trainer for LMPGNN model
    
    Supports transductive learning: uses full graph structure for message passing
    but computes loss only on training triples.
    """
    
    def __init__(self, model, train_triples, graph_triples=None,
                 device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_triples = train_triples
        
        graph_triples = graph_triples if graph_triples is not None else train_triples
        
        # Build graph structure (bidirectional edges for GNN message passing)
        self.edge_index = torch.tensor([
            [t[0] for t in graph_triples] + [t[2] for t in graph_triples],
            [t[2] for t in graph_triples] + [t[0] for t in graph_triples]
        ], dtype=torch.long, device=self.device)
        
        self.edge_type = torch.tensor(
            [t[1] for t in graph_triples] + [t[1] for t in graph_triples],
            dtype=torch.long, device=self.device
        )
        
    def train(self, epochs: int = 200, lr: float = 0.001, 
              batch_size: int = 256, neg_samples: int = 5,
              weight_decay: float = 5e-4, margin: float = 1.0,
              patience: int = 20, val_triples=None,
              full_batch: bool = True, val_every: int = 10) -> Dict[str, List[float]]:
        """Train the model with margin-based ranking loss"""
        if full_batch:
            return self._train_full_batch(
                epochs=epochs,
                lr=lr,
                neg_samples=neg_samples,
                weight_decay=weight_decay,
                margin=margin,
                patience=patience,
                val_triples=val_triples,
                val_every=val_every,
            )
        
        dataset = TripletDataset(self.train_triples, self.model.num_entities, neg_samples)
        dataloader = DataLoader(dataset, batch_size=batch_size, 
                               shuffle=True, collate_fn=collate_fn)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        
        history = {'loss': [], 'val_mrr': []}
        best_val_mrr = 0
        patience_counter = 0
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch in pbar:
                heads = batch['head'].to(self.device)
                relations = batch['relation'].to(self.device)
                tails = batch['tail'].to(self.device)
                neg_tails = batch['neg_tails'].to(self.device)
                
                node_embeddings = self.model(self.edge_index, self.edge_type)
                rel_embeddings = self.model.get_relation_embedding(relations)
                
                head_emb = node_embeddings[heads]
                tail_emb = node_embeddings[tails]
                
                pos_score = self.model.score_triple(head_emb, rel_embeddings, tail_emb)
                
                neg_scores = []
                for i in range(neg_tails.size(1)):
                    neg_tail_emb = node_embeddings[neg_tails[:, i]]
                    neg_score = self.model.score_triple(head_emb, rel_embeddings, neg_tail_emb)
                    neg_scores.append(neg_score)
                neg_scores = torch.stack(neg_scores, dim=1)
                
                loss = F.relu(margin - pos_score.unsqueeze(1) + neg_scores).mean()
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                del pos_score, neg_scores, loss
            
            scheduler.step()
            avg_loss = total_loss / len(dataloader)
            history['loss'].append(avg_loss)
            
            # Validation
            if val_every and val_triples and (epoch + 1) % val_every == 0:
                val_mrr = self._evaluate_mrr(val_triples)
                history['val_mrr'].append(val_mrr)
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val MRR={val_mrr:.4f}")
                
                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            elif (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")
            
            if torch.cuda.is_available() and (epoch + 1) % 20 == 0:
                torch.cuda.empty_cache()
        
        return history

    def _sample_negative_tails(self, triples, neg_samples):
        positive_set = set((h, r, t) for h, r, t in self.train_triples)
        neg_tails = []
        for h, r, t in triples:
            row = []
            while len(row) < neg_samples:
                neg_t = random.randint(0, self.model.num_entities - 1)
                if (h, r, neg_t) not in positive_set:
                    row.append(neg_t)
            neg_tails.append(row)
        return torch.tensor(neg_tails, dtype=torch.long, device=self.device)

    def _sample_negative_heads(self, triples, neg_samples):
        positive_set = set((h, r, t) for h, r, t in self.train_triples)
        neg_heads = []
        for h, r, t in triples:
            row = []
            while len(row) < neg_samples:
                neg_h = random.randint(0, self.model.num_entities - 1)
                if (neg_h, r, t) not in positive_set:
                    row.append(neg_h)
            neg_heads.append(row)
        return torch.tensor(neg_heads, dtype=torch.long, device=self.device)

    def _train_full_batch(self, epochs: int = 200, lr: float = 0.001,
                          neg_samples: int = 5, weight_decay: float = 5e-4,
                          margin: float = 1.0, patience: int = 20,
                          val_triples=None, val_every: int = 10) -> Dict[str, List[float]]:
        """Full-graph training: one GNN forward per epoch for reproducible paper runs."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

        triples_tensor = torch.tensor(self.train_triples, dtype=torch.long, device=self.device)
        heads = triples_tensor[:, 0]
        relations = triples_tensor[:, 1]
        tails = triples_tensor[:, 2]

        history = {'loss': [], 'val_mrr': []}
        best_val_mrr = 0
        patience_counter = 0

        pbar = tqdm(range(epochs), desc='Full-batch training')
        for epoch in pbar:
            self.model.train()
            neg_tails = self._sample_negative_tails(self.train_triples, neg_samples)
            neg_heads = self._sample_negative_heads(self.train_triples, neg_samples)

            node_embeddings = self.model(self.edge_index, self.edge_type)
            rel_embeddings = self.model.get_relation_embedding(relations)
            head_emb = node_embeddings[heads]
            tail_emb = node_embeddings[tails]

            pos_score = self.model.score_triple(head_emb, rel_embeddings, tail_emb)
            neg_tail_emb = node_embeddings[neg_tails]
            neg_head_emb = head_emb.unsqueeze(1).expand(-1, neg_samples, -1)
            neg_rel_emb = rel_embeddings.unsqueeze(1).expand(-1, neg_samples, -1)
            neg_tail_scores = self.model.score_triple(neg_head_emb, neg_rel_emb, neg_tail_emb)
            neg_head_candidates = node_embeddings[neg_heads]
            neg_tail_ref = tail_emb.unsqueeze(1).expand(-1, neg_samples, -1)
            neg_head_scores = self.model.score_triple(neg_head_candidates, neg_rel_emb, neg_tail_ref)
            neg_scores = torch.cat([neg_tail_scores, neg_head_scores], dim=1)

            loss = F.relu(margin - pos_score.unsqueeze(1) + neg_scores).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            avg_loss = float(loss.item())
            history['loss'].append(avg_loss)
            pbar.set_postfix({'loss': f'{avg_loss:.4f}'})

            if val_every and val_triples and (epoch + 1) % val_every == 0:
                val_mrr = self._evaluate_mrr(val_triples)
                history['val_mrr'].append(val_mrr)
                print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val MRR={val_mrr:.4f}")
                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break

            if torch.cuda.is_available() and (epoch + 1) % 20 == 0:
                torch.cuda.empty_cache()

        return history
    
    def _evaluate_mrr(self, triples, max_eval=200):
        """Quick MRR evaluation on validation set"""
        self.model.eval()
        mrr = 0.0
        eval_triples = triples[:max_eval]
        
        with torch.no_grad():
            node_emb = self.model(self.edge_index, self.edge_type)
            
            for h, r, t in eval_triples:
                h_emb = node_emb[h].unsqueeze(0)
                r_emb = self.model.get_relation_embedding(
                    torch.tensor([r], device=self.device)
                )
                scores = self.model.score_triple(
                    h_emb.expand(node_emb.size(0), -1),
                    r_emb.expand(node_emb.size(0), -1),
                    node_emb,
                )
                rank = (scores >= scores[t]).sum().item()
                mrr += 1.0 / max(rank, 1)
        
        return mrr / len(eval_triples)
    
    def get_embeddings(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get trained entity and relation embeddings"""
        self.model.eval()
        with torch.no_grad():
            node_embeddings = self.model(self.edge_index, self.edge_type)
            rel_embeddings = self.model.relation_embedding.weight
        return node_embeddings.detach().cpu().numpy(), rel_embeddings.detach().cpu().numpy()
    
    def save_model(self, filepath: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'edge_index': self.edge_index.cpu(),
            'edge_type': self.edge_type.cpu(),
            'model_config': getattr(self.model, 'model_config', {}),
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.edge_index = checkpoint['edge_index'].to(self.device)
        self.edge_type = checkpoint['edge_type'].to(self.device)
        print(f"Model loaded from {filepath}")
