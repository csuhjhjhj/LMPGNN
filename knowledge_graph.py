"""
Knowledge Graph Construction Module
Builds a knowledge graph from rail transit manufacturing process data.
"""
import json
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
import networkx as nx
import numpy as np
from pathlib import Path
import random


class ManufacturingKG:
    """Rail Transit Manufacturing Knowledge Graph"""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity2id: Dict[str, int] = {}
        self.id2entity: Dict[int, str] = {}
        self.relation2id: Dict[str, int] = {}
        self.id2relation: Dict[int, str] = {}
        self.triples: List[Tuple[int, int, int]] = []  # (head, relation, tail)
        self.entity_types: Dict[str, str] = {}
        self.type_entities: Dict[str, Set[str]] = defaultdict(set)
        self.relation_counts: Dict[str, int] = defaultdict(int)
        
    def load_from_json(self, filepath: str) -> None:
        """Load triples from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Loaded {len(data)} triples from {filepath}")
        
        entities = set()
        relations = set()
        
        for item in data:
            subject = item['subject'].strip()
            predicate = item['predicate'].strip()
            obj = item['object'].strip()
            entities.add(subject)
            entities.add(obj)
            relations.add(predicate)
            self.relation_counts[predicate] += 1
        
        for idx, entity in enumerate(sorted(entities)):
            self.entity2id[entity] = idx
            self.id2entity[idx] = entity
            
        for idx, relation in enumerate(sorted(relations)):
            self.relation2id[relation] = idx
            self.id2relation[idx] = relation
        
        for item in data:
            subject = item['subject'].strip()
            predicate = item['predicate'].strip()
            obj = item['object'].strip()
            
            h_id = self.entity2id[subject]
            r_id = self.relation2id[predicate]
            t_id = self.entity2id[obj]
            
            self.triples.append((h_id, r_id, t_id))
            self.graph.add_edge(subject, obj, relation=predicate)
            self._infer_entity_type(subject, predicate, obj)
        
        print(f"Entities: {len(self.entity2id)}")
        print(f"Relations: {len(self.relation2id)}")
        print(f"Triples: {len(self.triples)}")
        
    def _infer_entity_type(self, subject: str, predicate: str, obj: str) -> None:
        """Infer entity type based on relation and keywords"""
        process_kw = ['焊', '冲压', '铸造', '热处理', '切削', '加工', '工艺']
        material_kw = ['钢', '铝', '合金', '材料', '材质']
        equipment_kw = ['机', '设备', '装置', '系统']
        component_kw = ['车体', '转向架', '车轮', '轴', '构架', '底架']
        
        def classify(entity: str) -> str:
            if any(kw in entity for kw in process_kw):
                return "Process"
            elif any(kw in entity for kw in material_kw):
                return "Material"
            elif any(kw in entity for kw in equipment_kw):
                return "Equipment"
            elif any(kw in entity for kw in component_kw):
                return "Component"
            elif predicate in ['适用材料', '材料要求']:
                return "Material"
            elif predicate in ['应用场景', '加工对象']:
                return "Application"
            elif predicate in ['优点', '缺点', '特点']:
                return "Property"
            return "General"
        
        if subject not in self.entity_types:
            etype = classify(subject)
            self.entity_types[subject] = etype
            self.type_entities[etype].add(subject)
        if obj not in self.entity_types and len(obj) < 50:
            etype = classify(obj)
            self.entity_types[obj] = etype
            self.type_entities[etype].add(obj)
    
    def get_entity_neighbors(self, entity: str) -> Dict:
        """Get neighbors of an entity"""
        if entity not in self.graph:
            return {"in": [], "out": []}
        neighbors = {"in": [], "out": []}
        for _, target, data in self.graph.out_edges(entity, data=True):
            neighbors["out"].append({
                "entity": target,
                "relation": data.get("relation", ""),
            })
        for source, _, data in self.graph.in_edges(entity, data=True):
            neighbors["in"].append({
                "entity": source,
                "relation": data.get("relation", ""),
            })
        return neighbors
    
    def get_statistics(self) -> Dict:
        """Get graph statistics"""
        return {
            "num_entities": len(self.entity2id),
            "num_relations": len(self.relation2id),
            "num_triples": len(self.triples),
            "entity_types": {k: len(v) for k, v in self.type_entities.items()},
            "top_relations": sorted(self.relation_counts.items(), 
                                   key=lambda x: x[1], reverse=True)[:20],
            "graph_density": nx.density(self.graph),
        }
    
    def save(self, filepath: str) -> None:
        """Save knowledge graph"""
        data = {
            "entity2id": self.entity2id,
            "id2entity": self.id2entity,
            "relation2id": self.relation2id,
            "id2relation": self.id2relation,
            "triples": self.triples,
            "entity_types": self.entity_types,
            "type_entities": {k: list(v) for k, v in self.type_entities.items()},
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"KG saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load knowledge graph"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.entity2id = data["entity2id"]
        self.id2entity = data["id2entity"]
        self.relation2id = data["relation2id"]
        self.id2relation = data["id2relation"]
        self.triples = data["triples"]
        self.entity_types = data["entity_types"]
        self.type_entities = {k: set(v) for k, v in data["type_entities"].items()}
        for h, r, t in self.triples:
            self.graph.add_edge(self.id2entity[h], self.id2entity[t], 
                              relation=self.id2relation[r])
        print(f"KG loaded: {len(self.entity2id)} entities, {len(self.triples)} triples")


def split_triples(triples: List[Tuple[int, int, int]], 
                  train_ratio: float = 0.7, 
                  val_ratio: float = 0.2,
                  seed: int = 42) -> Tuple[List, List, List]:
    """Split triples into train/val/test sets"""
    random.seed(seed)
    shuffled = list(triples)
    random.shuffle(shuffled)
    
    n = len(shuffled)
    train_size = int(n * train_ratio)
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    test_size = int(n * test_ratio)
    val_size = n - train_size - test_size
    
    train = shuffled[:train_size]
    val = shuffled[train_size:train_size + val_size]
    test = shuffled[train_size + val_size:]
    
    print(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def build_knowledge_graph(data_path: str, save_path: str = None) -> ManufacturingKG:
    """Build knowledge graph from data file"""
    kg = ManufacturingKG()
    kg.load_from_json(data_path)
    
    if save_path:
        kg.save(save_path)
    
    stats = kg.get_statistics()
    print(f"\n=== Knowledge Graph Statistics ===")
    print(f"Entities: {stats['num_entities']}")
    print(f"Relations: {stats['num_relations']}")
    print(f"Triples: {stats['num_triples']}")
    print(f"Density: {stats['graph_density']:.6f}")
    print(f"\nEntity type distribution:")
    for etype, count in stats['entity_types'].items():
        print(f"  {etype}: {count}")
    
    return kg
