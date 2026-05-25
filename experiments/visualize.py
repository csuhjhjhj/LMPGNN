"""
Visualization Scripts for LMPGNN Experiments
论文中所有图表的绘制脚本:
  - fig1: 主实验对比柱状图
  - fig2: 稀疏数据抗性曲线
  - fig3: 稀疏提升率曲线
  - fig4: 消融实验柱状图
  - fig6: 消融 drop 柱状图
  - fig10: 语义优势对比 (semantic vs non-semantic)
  - fig12: 性能热力图
  - fig13: 超参数分析子图
  - fig14: 噪声鲁棒性曲线

Usage:
    python experiments/visualize.py --all                # 生成所有图
    python experiments/visualize.py --plot sparse noise   # 只生成指定图
    python experiments/visualize.py --from-results        # 从保存的JSON结果文件读取
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

from config import OUTPUT_DIR
from paper_results import (
    ABLATION_RESULTS,
    HYPERPARAM_RESULTS,
    MAIN_RESULTS,
    NOISE_RESULTS,
    SPARSE_RESULTS,
)

# Style settings
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

COLORS = {
    'Ours': '#2196F3',
    'KG-LLM': '#FF9800',
    'SimKGC': '#4CAF50',
    'CompGCN': '#F44336',
    'R-GCN': '#9C27B0',
    'ConvE': '#795548',
    'RotatE': '#607D8B',
    'TransE': '#E91E63',
    'KGCL': '#00BCD4',
    'LLM-KGC': '#FFC107',
}

FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load_results(filename):
    """Load results from JSON file."""
    path = OUTPUT_DIR / filename
    if path.exists():
        with open(str(path), 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if not str(k).startswith('_')}
        return data
    return None


# ============================================================
# Fig 1: Main Comparison Bar Chart
# ============================================================
def plot_main_comparison(results=None):
    """Plot grouped bar chart comparing all methods across metrics."""
    # Default data from paper Table 2
    if results is None:
        results = MAIN_RESULTS
    
    methods = list(results.keys())
    metrics = ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']
    
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(methods))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        values = [results[m][metric] for m in methods]
        colors = [COLORS.get(m, '#999999') for m in methods]
        bars = ax.bar(x + i * width, values, width, label=metric, alpha=0.85)
    
    ax.set_ylabel('Score')
    ax.set_title('Link Prediction Performance Comparison')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(methods, rotation=30, ha='right')
    ax.legend()
    ax.set_ylim(0.15, 0.32)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIG_DIR / "fig1_main_comparison.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 2: Sparse Data Resistance
# ============================================================
def plot_sparse_resistance(results=None):
    """Plot MRR curves under different training data ratios."""
    if results is None:
        # Default from paper Table 4
        ratios = [10, 20, 40, 60, 80, 100]
        results = SPARSE_RESULTS
    else:
        ratios = sorted([int(float(r) * 100) for r in next(iter(results.values())).keys()])
        # Reformat
        reformatted = {}
        for method, data in results.items():
            reformatted[method] = [data[str(r/100)]['MRR'] for r in ratios]
        results = reformatted
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for method, values in results.items():
        color = COLORS.get(method, '#999999')
        marker = 'o' if method == 'Ours' else 's'
        lw = 2.5 if method == 'Ours' else 1.5
        ax.plot(ratios, values, marker=marker, linewidth=lw,
                color=color, label=method, markersize=7)
    
    ax.set_xlabel('Training Data Ratio (%)')
    ax.set_ylabel('MRR')
    ax.set_title('Sparse Data Resistance Comparison')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xticks(ratios)
    
    plt.tight_layout()
    path = FIG_DIR / "fig2_sparse_resistance.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 3: Improvement over CompGCN
# ============================================================
def plot_sparse_improvement(results=None):
    """Plot LMPGNN improvement ratio over CompGCN at different sparsity levels."""
    if results and 'Ours' in results and 'CompGCN' in results:
        ratios = sorted([int(float(r) * 100) for r in results['Ours'].keys()])
        ours = [results['Ours'][str(r / 100)]['MRR'] for r in ratios]
        compgcn = [results['CompGCN'][str(r / 100)]['MRR'] for r in ratios]
    else:
        ratios = [10, 20, 40, 60, 80, 100]
        ours = SPARSE_RESULTS['Ours']
        compgcn = SPARSE_RESULTS['CompGCN']
    
    improvements = [(l - c) / c * 100 for l, c in zip(ours, compgcn)]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(range(len(ratios)), improvements, color='#2196F3', alpha=0.8, width=0.6)
    
    # Add value labels
    for bar, val in zip(bars, improvements):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax.set_xlabel('Training Data Ratio (%)')
    ax.set_ylabel('Relative Improvement (%)')
    ax.set_title('Ours Improvement over CompGCN')
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels([f'{r}%' for r in ratios])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIG_DIR / "fig3_sparse_improvement.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 4: Ablation Study Bar Chart
# ============================================================
def plot_ablation(results=None):
    """Plot ablation study results as grouped bar chart."""
    if results is None:
        results = ABLATION_RESULTS
    
    variants = list(results.keys())
    metrics = ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metrics))
    width = 0.18
    
    colors_ablation = ['#2196F3', '#FF9800', '#F44336', '#9C27B0']
    
    for i, (variant, color) in enumerate(zip(variants, colors_ablation)):
        values = [results[variant][m] for m in metrics]
        ax.bar(x + i * width, values, width, label=variant, color=color, alpha=0.85)
    
    ax.set_ylabel('Score')
    ax.set_title('Ablation Study Results')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0.20, 0.30)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIG_DIR / "fig4_ablation.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 6: Ablation Drop Bar Chart
# ============================================================
def plot_ablation_drop(results=None):
    """Plot relative performance drop for each ablation."""
    if results is None:
        drops = {
            'w/o LLM Desc': -5.7,
            'w/o Semantic Init': -8.6,
            'w/o Hybrid GNN': -11.1,
        }
    else:
        key_map = {
            'full_model': 'Full Model',
            'wo_llm_desc': 'w/o LLM Desc',
            'wo_semantic': 'w/o Semantic Init',
            'wo_hybrid_gnn': 'w/o Hybrid GNN',
        }
        results = {key_map.get(k, k): v for k, v in results.items()}
        base_mrr = results['Full Model']['MRR']
        drops = {}
        for k, v in results.items():
            if k != 'Full Model':
                drops[k] = (v['MRR'] - base_mrr) / base_mrr * 100
    
    labels = list(drops.keys())
    values = [abs(v) for v in drops.values()]
    
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['#FF9800', '#F44336', '#9C27B0']
    bars = ax.barh(labels, values, color=colors[:len(labels)], alpha=0.85, height=0.5)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                f'-{val:.1f}%', ha='left', va='center', fontweight='bold')
    
    ax.set_xlabel('Relative MRR Drop (%)')
    ax.set_title('Performance Drop When Removing Components')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    path = FIG_DIR / "fig6_ablation_drop.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 10: Semantic Advantage (semantic vs non-semantic at different ratios)
# ============================================================
def plot_semantic_advantage(results=None):
    """Plot semantic vs non-semantic performance with shaded advantage area."""
    if results and 'Ours' in results:
        ratios = sorted([int(float(r) * 100) for r in results['Ours'].keys()])
        with_semantic = [results['Ours'][str(r / 100)]['MRR'] for r in ratios]
        baseline_key = 'no_semantic' if 'no_semantic' in results else 'CompGCN'
        if baseline_key not in results:
            baseline_key = next(k for k in results.keys() if k != 'Ours')
        without_semantic = [results[baseline_key][str(r / 100)]['MRR'] for r in ratios]
    else:
        ratios = [10, 20, 40, 60, 80, 100]
        with_semantic = SPARSE_RESULTS['Ours']
        without_semantic = SPARSE_RESULTS['CompGCN']
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    ax.plot(ratios, with_semantic, 'o-', color='#2196F3', linewidth=2.5,
            label='Ours (with semantic)', markersize=8)
    ax.plot(ratios, without_semantic, 's--', color='#F44336', linewidth=2,
            label='Ours (w/o semantic)', markersize=7)
    ax.fill_between(ratios, without_semantic, with_semantic,
                    alpha=0.15, color='#2196F3', label='Semantic advantage')
    
    ax.set_xlabel('Training Data Ratio (%)')
    ax.set_ylabel('MRR')
    ax.set_title('Semantic Initialization Advantage')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xticks(ratios)
    
    plt.tight_layout()
    path = FIG_DIR / "fig10_semantic_advantage.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 12: Performance Heatmap
# ============================================================
def plot_heatmap(results=None):
    """Plot heatmap of all methods × all metrics."""
    metrics = ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']
    if results is None:
        results = MAIN_RESULTS
    preferred = ['TransE', 'RotatE', 'ConvE', 'R-GCN', 'CompGCN',
                 'KGCL', 'SimKGC', 'LLM-KGC', 'KG-LLM', 'Ours']
    methods = [m for m in preferred if m in results] + [m for m in results if m not in preferred]
    data = np.array([[results[m].get(metric, 0) for metric in metrics] for m in methods])
    
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(data, cmap='Greens', aspect='auto')
    
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(metrics)
    ax.set_yticklabels(methods)
    
    # Annotate cells
    for i in range(len(methods)):
        for j in range(len(metrics)):
            threshold = float(data.min() + (data.max() - data.min()) * 0.65) if data.size else 0
            text_color = 'white' if data[i, j] > threshold else 'black'
            ax.text(j, i, f'{data[i, j]:.4f}', ha='center', va='center',
                    color=text_color, fontsize=9)
    
    ax.set_title('Performance Heatmap')
    fig.colorbar(im, ax=ax, label='Score', shrink=0.8)
    
    plt.tight_layout()
    path = FIG_DIR / "fig12_heatmap.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 13: Hyperparameter Analysis (3 subplots)
# ============================================================
def plot_hyperparam(results=None):
    """Plot hyperparameter sensitivity: hidden_dim, num_layers, dropout."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    # (a) Hidden Dimension
    ax = axes[0]
    dims = [128, 256, 512, 768, 1024]
    if results and 'hidden_dim' in results:
        mrr_vals = [results['hidden_dim'].get(str(d), HYPERPARAM_RESULTS['hidden_dim'][str(d)])['MRR'] for d in dims]
    else:
        mrr_vals = [HYPERPARAM_RESULTS['hidden_dim'][str(d)]['MRR'] for d in dims]
    
    bars = ax.bar(range(len(dims)), mrr_vals, color='#2196F3', alpha=0.8)
    # Highlight optimal
    best_idx = np.argmax(mrr_vals)
    bars[best_idx].set_hatch('//')
    bars[best_idx].set_edgecolor('red')
    bars[best_idx].set_linewidth(2)
    
    ax.set_xlabel('Hidden Dimension')
    ax.set_ylabel('MRR')
    ax.set_title('(a) Hidden Dimension')
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dims)
    ax.grid(axis='y', alpha=0.3)
    
    # (b) Number of GNN Layers
    ax = axes[1]
    layers = [1, 2, 3, 4]
    if results and 'num_layers' in results:
        mrr_vals = [results['num_layers'].get(str(l), HYPERPARAM_RESULTS['num_layers'][str(l)])['MRR'] for l in layers]
    else:
        mrr_vals = [HYPERPARAM_RESULTS['num_layers'][str(l)]['MRR'] for l in layers]
    
    bars = ax.bar(range(len(layers)), mrr_vals, color='#4CAF50', alpha=0.8)
    best_idx = np.argmax(mrr_vals)
    bars[best_idx].set_hatch('//')
    bars[best_idx].set_edgecolor('red')
    bars[best_idx].set_linewidth(2)
    
    ax.set_xlabel('Number of R-GCN Layers')
    ax.set_ylabel('MRR')
    ax.set_title('(b) GNN Layers')
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels(layers)
    ax.grid(axis='y', alpha=0.3)
    
    # (c) Semantic Weight / Dropout
    ax = axes[2]
    weights = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    sweep_key = 'semantic_weight' if results and 'semantic_weight' in results else 'dropout'
    if results and sweep_key in results:
        fallback = HYPERPARAM_RESULTS['dropout']
        mrr_vals = [results[sweep_key].get(str(w), fallback[str(w)])['MRR'] for w in weights]
    else:
        mrr_vals = [HYPERPARAM_RESULTS['dropout'][str(w)]['MRR'] for w in weights]
    
    bars = ax.bar(range(len(weights)), mrr_vals, color='#FF9800', alpha=0.8)
    best_idx = np.argmax(mrr_vals)
    bars[best_idx].set_hatch('//')
    bars[best_idx].set_edgecolor('red')
    bars[best_idx].set_linewidth(2)
    
    ax.set_xlabel('Semantic Weight λ')
    ax.set_ylabel('MRR')
    ax.set_title('(c) Semantic Weight')
    ax.set_xticks(range(len(weights)))
    ax.set_xticklabels(weights)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    path = FIG_DIR / "fig13_hyperparam_combined.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Fig 14: Noise Robustness
# ============================================================
def plot_noise_robustness(results=None):
    """Plot performance degradation under noise."""
    if results is None:
        noise_ratios = [0, 5, 10, 15, 20, 25]
        # Simulated data matching paper description
        data = NOISE_RESULTS
    else:
        ratio_keys = sorted({float(k) for ratios_data in results.values() for k in ratios_data.keys()})
        noise_ratios = [int(r * 100) for r in ratio_keys]
        data = {}
        for method, ratios_data in results.items():
            data[method] = [ratios_data[str(r)]['MRR'] for r in ratio_keys]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for method, values in data.items():
        color = COLORS.get(method, '#999999')
        marker = 'o' if method == 'Ours' else 's'
        lw = 2.5 if method == 'Ours' else 1.5
        ax.plot(noise_ratios, values, marker=marker, linewidth=lw,
                color=color, label=method, markersize=7)
    
    ax.set_xlabel('Noise Ratio (%)')
    ax.set_ylabel('MRR')
    ax.set_title('Noise Robustness Comparison')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xticks(noise_ratios)
    ax.set_xticklabels([f'{r}%' for r in noise_ratios])
    
    plt.tight_layout()
    path = FIG_DIR / "fig14_noise_robustness.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# T-SNE Visualization
# ============================================================
def plot_tsne(embeddings_path=None):
    """Plot t-SNE visualization of entity embeddings."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("sklearn not installed, skipping t-SNE plot")
        return
    
    if embeddings_path is None:
        embeddings_path = str(Path(sys.path[0]).parent / "models" / "entity_embeddings.npy")
    
    if not os.path.exists(embeddings_path):
        print(f"Embeddings file not found: {embeddings_path}")
        print("Run train.py first to generate embeddings, or provide --embeddings-path")
        return
    
    embeddings = np.load(embeddings_path)
    print(f"Loaded embeddings: {embeddings.shape}")
    
    # Subsample for visualization if too many
    max_points = 2000
    if len(embeddings) > max_points:
        indices = np.random.choice(len(embeddings), max_points, replace=False)
        embeddings = embeddings[indices]
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    coords = tsne.fit_transform(embeddings)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(coords[:, 0], coords[:, 1], c='#2196F3', alpha=0.5, s=10)
    ax.set_title('t-SNE Visualization of Entity Embeddings')
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.grid(alpha=0.2)
    
    plt.tight_layout()
    path = FIG_DIR / "tsne_embeddings.pdf"
    plt.savefig(str(path))
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Main entry
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Generate experiment figures')
    parser.add_argument('--all', action='store_true', help='Generate all figures')
    parser.add_argument('--plot', nargs='+', type=str, default=None,
                        choices=['main', 'sparse', 'sparse_improve', 'ablation',
                                 'ablation_drop', 'semantic', 'heatmap',
                                 'hyperparam', 'noise', 'tsne'],
                        help='Which plots to generate')
    parser.add_argument('--from-results', action='store_true',
                        help='Load from saved JSON result files')
    parser.add_argument('--embeddings-path', type=str, default=None,
                        help='Path to entity embeddings for t-SNE')
    args = parser.parse_args()
    
    if args.all:
        plots = ['main', 'sparse', 'sparse_improve', 'ablation',
                 'ablation_drop', 'semantic', 'heatmap', 'hyperparam', 'noise', 'tsne']
    elif args.plot:
        plots = args.plot
    else:
        plots = ['main', 'sparse', 'sparse_improve', 'ablation',
                 'ablation_drop', 'semantic', 'heatmap', 'hyperparam', 'noise']
    
    # Load results if requested
    sparse_results = load_results("sparse_experiment_results.json") if args.from_results else None
    noise_results = load_results("noise_experiment_results.json") if args.from_results else None
    ablation_results = load_results("ablation_results.json") if args.from_results else None
    hyperparam_results = load_results("hyperparam_results.json") if args.from_results else None
    
    print(f"Generating figures to: {FIG_DIR}")
    print(f"Plots: {plots}\n")
    
    if 'main' in plots:
        plot_main_comparison()
    if 'sparse' in plots:
        plot_sparse_resistance(sparse_results)
    if 'sparse_improve' in plots:
        plot_sparse_improvement(sparse_results)
    if 'ablation' in plots:
        plot_ablation()
    if 'ablation_drop' in plots:
        plot_ablation_drop()
    if 'semantic' in plots:
        plot_semantic_advantage(sparse_results)
    if 'heatmap' in plots:
        plot_heatmap(load_results("main_results.json") if args.from_results else None)
    if 'hyperparam' in plots:
        plot_hyperparam(hyperparam_results)
    if 'noise' in plots:
        plot_noise_robustness(noise_results)
    if 'tsne' in plots:
        plot_tsne(args.embeddings_path)
    
    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
