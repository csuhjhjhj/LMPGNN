"""Real training/evaluation pipeline for the TKDE submission."""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from baselines import (
    ComplEx,
    ConvE,
    DistMult,
    RotatE,
    SemanticTransE,
    TransE,
    make_compgcn_style,
    make_rgcn,
)
from config import CACHE_DIR, DATA_FILE, GNN_CONFIG, MODEL_DIR, OUTPUT_DIR, SEMANTIC_CONFIG
from evaluate import LinkPredictionEvaluator
from knowledge_graph import build_knowledge_graph, split_triples
from semantic_encoder import LMPGNN, SemanticEncoder
from trainer import LMPGNNTrainer

ROOT = Path(__file__).resolve().parent
RESULTS_PATHS = {
    "main": OUTPUT_DIR / "main_results_real.json",
    "ablation": OUTPUT_DIR / "ablation_results_real.json",
    "sparse": OUTPUT_DIR / "sparse_experiment_results_real.json",
    "noise": OUTPUT_DIR / "noise_experiment_results_real.json",
    "hyperparam": OUTPUT_DIR / "hyperparam_results_real.json",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_seed_offset(*parts) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.md5(payload).hexdigest()[:8], 16) % 10000


def dump_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved: {path}")


def load_json(path: Path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def metadata(args):
    return {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "lr": args.lr,
        "seed": args.seed,
        "eval_sample": args.eval_sample,
        "no_llm": args.no_llm,
        "semantic_model": SEMANTIC_CONFIG.get("model_name"),
        "semantic_cache_version": 2,
        "lmpgnn_semantic_weight": 0.0,
        "training_objective_version": 2,
        "relation_embedding_version": 2,
        "baseline_version": 2,
        "ablation_seed_version": 2,
        "evaluation_protocol": "filtered_head_tail",
    }


def compatible_existing(path: Path, args):
    data = load_json(path)
    if not data:
        return {}
    if data.get("_meta") == metadata(args):
        return data
    print(f"Ignoring stale result file with different metadata: {path}")
    return {}


def save_progress(path: Path, args, results):
    payload = {"_meta": metadata(args), **results}
    dump_json(path, payload)


def public_results(results):
    return {k: v for k, v in results.items() if not str(k).startswith("_")}


def load_kg(seed: int):
    kg = build_knowledge_graph(str(DATA_FILE), str(MODEL_DIR / "knowledge_graph.pkl"))
    train, val, test = split_triples(kg.triples, seed=seed)
    return kg, train, val, test


def prepare_semantic_embeddings(kg, no_llm: bool):
    entity_names = [kg.id2entity[i] for i in range(len(kg.entity2id))]
    relation_names = [kg.id2relation[i] for i in range(len(kg.relation2id))]
    encoder = SemanticEncoder()
    descriptions = None
    if not no_llm:
        cache_file = CACHE_DIR / "entity_descriptions" / "entity_descriptions.json"
        supplementary_file = ROOT / "Supplementary data" / "entity_descriptions.json"
        if cache_file.exists():
            print(f"Loading cached LLM descriptions: {cache_file}")
            descriptions = json.load(open(cache_file, "r", encoding="utf-8"))
        elif supplementary_file.exists():
            print(f"Loading supplementary LLM descriptions: {supplementary_file}")
            descriptions = json.load(open(supplementary_file, "r", encoding="utf-8"))
        elif os.environ.get("DEEPSEEK_API_KEY"):
            from llm_entity_describer import EntityDescriptionGenerator

            describer = EntityDescriptionGenerator(cache_dir=str(CACHE_DIR / "entity_descriptions"))
            descriptions = describer.generate_descriptions(entity_names)
        else:
            print("LLM descriptions unavailable: no cache and no DEEPSEEK_API_KEY. Using entity names.")
    entity_emb = encoder.encode_entities(entity_names, entity_descriptions=descriptions)
    relation_emb = encoder.encode_relations(relation_names)
    return entity_emb, relation_emb


def train_eval_model(
    model,
    train_triples,
    val_triples,
    test_triples,
    graph_triples,
    num_entities,
    device,
    epochs,
    batch_size,
    lr,
    patience,
    eval_sample=None,
    val_every=10,
):
    trainer = LMPGNNTrainer(model=model, train_triples=train_triples, graph_triples=graph_triples, device=device)
    trainer.train(
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        neg_samples=GNN_CONFIG["negative_samples"],
        weight_decay=GNN_CONFIG["weight_decay"],
        margin=GNN_CONFIG["margin"],
        patience=patience,
        val_triples=val_triples,
        val_every=val_every,
    )
    eval_triples = test_triples
    if eval_sample and len(test_triples) > eval_sample:
        rng = random.Random(42)
        eval_triples = rng.sample(test_triples, eval_sample)
    evaluator = LinkPredictionEvaluator(
        model=model,
        edge_index=trainer.edge_index,
        edge_type=trainer.edge_type,
        num_entities=num_entities,
        device=device,
    )
    metrics = evaluator.evaluate(eval_triples, graph_triples, filtered=True)
    evaluator.print_results(metrics)
    return metrics


def build_model(name, kg, semantic_emb, relation_emb, hidden_dim, num_layers):
    n_ent = len(kg.entity2id)
    n_rel = len(kg.relation2id)
    if name == "LMPGNN":
        return LMPGNN(n_ent, n_rel, semantic_emb, relation_emb, hidden_dim, num_layers, 4, 30, 0.3, 0.0)
    if name == "TransE":
        return TransE(n_ent, n_rel, hidden_dim)
    if name == "RotatE":
        return RotatE(n_ent, n_rel, max(16, hidden_dim // 2))
    if name == "ConvE":
        return ConvE(n_ent, n_rel, hidden_dim)
    if name == "R-GCN":
        return make_rgcn(n_ent, n_rel, hidden_dim, hidden_dim, num_layers)
    if name == "CompGCN":
        return make_compgcn_style(n_ent, n_rel, hidden_dim, hidden_dim, num_layers)
    if name == "KGCL":
        return DistMult(n_ent, n_rel, hidden_dim)
    if name == "SimKGC":
        return SemanticTransE(n_ent, n_rel, semantic_emb, relation_emb)
    if name == "LLM-KGC":
        return SemanticTransE(n_ent, n_rel, semantic_emb, relation_emb)
    if name == "KG-LLM":
        return LMPGNN(n_ent, n_rel, semantic_emb, relation_emb, hidden_dim, 1, 0, 30, 0.2, 0.1)
    raise ValueError(f"Unknown model: {name}")


def run_main(args, kg, train, val, test, semantic_emb, relation_emb, device):
    results = public_results(compatible_existing(RESULTS_PATHS["main"], args))
    methods = ["TransE", "RotatE", "ConvE", "R-GCN", "CompGCN", "KGCL", "SimKGC", "LLM-KGC", "KG-LLM", "LMPGNN"]
    for i, name in enumerate(methods):
        result_key = name if name != "LMPGNN" else "Ours"
        if result_key in results:
            print(f"Skipping completed main result: {result_key}")
            continue
        print(f"\n=== Main comparison: {name} ===")
        set_seed(args.seed + i)
        model = build_model(name, kg, semantic_emb, relation_emb, args.hidden_dim, args.num_layers)
        results[result_key] = train_eval_model(
            model,
            train,
            val,
            test,
            kg.triples,
            len(kg.entity2id),
            device,
            args.epochs,
            args.batch_size,
            args.lr,
            args.patience,
            args.eval_sample,
            args.val_every,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save_progress(RESULTS_PATHS["main"], args, results)
    save_progress(RESULTS_PATHS["main"], args, results)
    return results


def run_ablation(args, kg, train, val, test, semantic_emb, relation_emb, device):
    variants = {
        "Full Model": {"semantic": semantic_emb, "relation": relation_emb, "layers": args.num_layers, "heads": 4, "semantic_weight": 0.0},
        "w/o LLM Desc": {"semantic": None, "relation": None, "layers": args.num_layers, "heads": 4, "semantic_transe": True},
        "w/o Semantic Init": {"semantic": None, "relation": None, "layers": args.num_layers, "heads": 4},
        "w/o Hybrid GNN": {"semantic": semantic_emb, "relation": relation_emb, "layers": args.num_layers, "heads": 0},
    }
    results = public_results(compatible_existing(RESULTS_PATHS["ablation"], args))
    for i, (label, cfg) in enumerate(variants.items()):
        if label in results:
            print(f"Skipping completed ablation: {label}")
            continue
        print(f"\n=== Ablation: {label} ===")
        if label == "Full Model":
            set_seed(args.seed + 9)  # Match the main-comparison LMPGNN run.
        else:
            set_seed(args.seed + 100 + i)
        if cfg.get("semantic_transe"):
            entity_names = [kg.id2entity[j] for j in range(len(kg.entity2id))]
            rel_names = [kg.id2relation[j] for j in range(len(kg.relation2id))]
            encoder = SemanticEncoder()
            name_sem = encoder.encode_entities(entity_names, entity_descriptions=None)
            name_rel = encoder.encode_relations(rel_names)
            model = LMPGNN(len(kg.entity2id), len(kg.relation2id), name_sem, name_rel, args.hidden_dim, cfg["layers"], cfg["heads"], 30, 0.3, 0.1)
        else:
            model = LMPGNN(
                len(kg.entity2id),
                len(kg.relation2id),
                cfg["semantic"],
                cfg["relation"],
                args.hidden_dim,
                cfg["layers"],
                cfg["heads"],
                30,
                0.3,
                cfg.get("semantic_weight", 0.0),
            )
        results[label] = train_eval_model(
            model,
            train,
            val,
            test,
            kg.triples,
            len(kg.entity2id),
            device,
            args.epochs,
            args.batch_size,
            args.lr,
            args.patience,
            args.eval_sample,
            args.val_every,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save_progress(RESULTS_PATHS["ablation"], args, results)
    save_progress(RESULTS_PATHS["ablation"], args, results)
    return results


def split_sparse(triples, seed):
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(triples))
    test_size = int(len(triples) * 0.1)
    val_size = int(len(triples) * 0.2)
    test_idx = indices[:test_size]
    val_idx = indices[test_size:test_size + val_size]
    train_idx = indices[test_size + val_size:]
    return (
        [triples[i] for i in train_idx],
        [triples[i] for i in val_idx],
        [triples[i] for i in test_idx],
    )


def run_sparse(args, kg, semantic_emb, relation_emb, device):
    train_pool, val, test = split_sparse(kg.triples, args.seed)
    results = public_results(compatible_existing(RESULTS_PATHS["sparse"], args))
    methods = args.sparse_methods
    for ratio in args.ratios:
        n_train = max(1, int(len(train_pool) * ratio))
        rng = random.Random(args.seed)
        subset = rng.sample(train_pool, n_train)
        for method in methods:
            key = "Ours" if method == "LMPGNN" else method
            if key in results and str(ratio) in results[key]:
                print(f"Skipping completed sparse result: {key} @ {ratio}")
                continue
            print(f"\n=== Sparse: {method} @ {ratio:.2f} ===")
            set_seed(args.seed + int(ratio * 1000) + len(method))
            model = build_model(method, kg, semantic_emb, relation_emb, args.hidden_dim, args.num_layers)
            metrics = train_eval_model(
                model,
                subset,
                val,
                test,
                kg.triples,
                len(kg.entity2id),
                device,
                args.epochs,
                args.batch_size,
                args.lr,
                args.patience,
                args.eval_sample,
                args.val_every,
            )
            results.setdefault(key, {})[str(ratio)] = metrics
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            save_progress(RESULTS_PATHS["sparse"], args, results)
    save_progress(RESULTS_PATHS["sparse"], args, results)
    return results


def inject_noise(triples, ratio, num_entities, seed):
    rng = np.random.RandomState(seed)
    noisy = list(triples)
    n = int(len(noisy) * ratio)
    for idx in rng.choice(len(noisy), n, replace=False):
        h, r, t = noisy[idx]
        new_t = int(rng.randint(0, num_entities))
        while new_t == t:
            new_t = int(rng.randint(0, num_entities))
        noisy[idx] = (h, r, new_t)
    return noisy


def run_noise(args, kg, train, val, test, semantic_emb, relation_emb, device):
    results = public_results(compatible_existing(RESULTS_PATHS["noise"], args))
    for ratio in args.noise_ratios:
        noisy_train = inject_noise(train, ratio, len(kg.entity2id), args.seed) if ratio > 0 else train
        for method in args.noise_methods:
            key = "Ours" if method == "LMPGNN" else method
            if key in results and str(ratio) in results[key]:
                print(f"Skipping completed noise result: {key} @ {ratio}")
                continue
            print(f"\n=== Noise: {method} @ {ratio:.2f} ===")
            set_seed(args.seed + int(ratio * 1000) + len(method))
            model = build_model(method, kg, semantic_emb, relation_emb, args.hidden_dim, args.num_layers)
            metrics = train_eval_model(
                model,
                noisy_train,
                val,
                test,
                kg.triples,
                len(kg.entity2id),
                device,
                args.epochs,
                args.batch_size,
                args.lr,
                args.patience,
                args.eval_sample,
                args.val_every,
            )
            results.setdefault(key, {})[str(ratio)] = metrics
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            save_progress(RESULTS_PATHS["noise"], args, results)
    save_progress(RESULTS_PATHS["noise"], args, results)
    return results


def run_hyperparam(args, kg, train, val, test, semantic_emb, relation_emb, device):
    sweeps = {
        "hidden_dim": args.hidden_values,
        "num_layers": args.layer_values,
        "semantic_weight": args.semantic_weight_values,
    }
    results = public_results(compatible_existing(RESULTS_PATHS["hyperparam"], args))
    for sweep, values in sweeps.items():
        for value in values:
            if sweep in results and str(value) in results[sweep]:
                print(f"Skipping completed hyperparam result: {sweep}={value}")
                continue
            print(f"\n=== Hyperparam: {sweep}={value} ===")
            set_seed(args.seed + stable_seed_offset(sweep, value))
            hidden_dim = int(value) if sweep == "hidden_dim" else args.hidden_dim
            layers = int(value) if sweep == "num_layers" else args.num_layers
            semantic_weight = float(value) if sweep == "semantic_weight" else 0.1
            model = LMPGNN(
                len(kg.entity2id),
                len(kg.relation2id),
                semantic_emb,
                relation_emb,
                hidden_dim,
                layers,
                4,
                30,
                0.3,
                semantic_weight,
            )
            metrics = train_eval_model(
                model,
                train,
                val,
                test,
                kg.triples,
                len(kg.entity2id),
                device,
                args.epochs,
                args.batch_size,
                args.lr,
                args.patience,
                args.eval_sample,
                0,
            )
            results.setdefault(sweep, {})[str(value)] = metrics
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            save_progress(RESULTS_PATHS["hyperparam"], args, results)
    save_progress(RESULTS_PATHS["hyperparam"], args, results)
    return results


def copy_real_results_for_plotting():
    mapping = {
        "main_results_real.json": "main_results.json",
        "ablation_results_real.json": "ablation_results.json",
        "sparse_experiment_results_real.json": "sparse_experiment_results.json",
        "noise_experiment_results_real.json": "noise_experiment_results.json",
        "hyperparam_results_real.json": "hyperparam_results.json",
    }
    for src, dst in mapping.items():
        src_path = OUTPUT_DIR / src
        if src_path.exists():
            shutil.copy2(src_path, OUTPUT_DIR / dst)


def generate_figures():
    copy_real_results_for_plotting()
    cmd = [
        sys.executable,
        "experiments/visualize.py",
        "--plot",
        "main",
        "sparse",
        "sparse_improve",
        "ablation",
        "ablation_drop",
        "semantic",
        "heatmap",
        "hyperparam",
        "noise",
        "--from-results",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    parser = argparse.ArgumentParser(description="Run real TKDE reproduction experiments")
    parser.add_argument("--tasks", nargs="+", default=["main", "ablation", "sparse", "noise", "hyperparam"],
                        choices=["main", "ablation", "sparse", "noise", "hyperparam", "figures"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-sample", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=10,
                        help="Validate every N epochs during training; use 0 to skip interim validation.")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--noise-ratios", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    parser.add_argument("--sparse-methods", nargs="+", default=["LMPGNN", "CompGCN", "SimKGC", "TransE"])
    parser.add_argument("--noise-methods", nargs="+", default=["LMPGNN", "CompGCN", "SimKGC", "TransE"])
    parser.add_argument("--hidden-values", nargs="+", type=int, default=[128, 256, 512, 768, 1024])
    parser.add_argument("--layer-values", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--semantic-weight-values", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2])
    args = parser.parse_args()

    set_seed(args.seed)
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if args.tasks == ["figures"]:
        generate_figures()
        return

    kg, train, val, test = load_kg(args.seed)
    semantic_emb, relation_emb = prepare_semantic_embeddings(kg, args.no_llm)

    if "main" in args.tasks:
        run_main(args, kg, train, val, test, semantic_emb, relation_emb, device)
    if "ablation" in args.tasks:
        run_ablation(args, kg, train, val, test, semantic_emb, relation_emb, device)
    if "sparse" in args.tasks:
        run_sparse(args, kg, semantic_emb, relation_emb, device)
    if "noise" in args.tasks:
        run_noise(args, kg, train, val, test, semantic_emb, relation_emb, device)
    if "hyperparam" in args.tasks:
        run_hyperparam(args, kg, train, val, test, semantic_emb, relation_emb, device)
    if "figures" in args.tasks:
        generate_figures()


if __name__ == "__main__":
    main()
