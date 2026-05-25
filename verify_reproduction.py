"""Audit real TKDE reproduction outputs before publishing the code."""
import argparse
import json
from pathlib import Path

from config import DATA_FILE, OUTPUT_DIR

REQUIRED_MAIN = ['TransE', 'RotatE', 'ConvE', 'R-GCN', 'CompGCN', 'KGCL', 'SimKGC', 'LLM-KGC', 'KG-LLM', 'Ours']
REQUIRED_METRICS = ['MRR', 'MR', 'Hits@1', 'Hits@3', 'Hits@10']
REQUIRED_ABLATION = ['Full Model', 'w/o LLM Desc', 'w/o Semantic Init', 'w/o Hybrid GNN']
REQUIRED_RATIOS = ['0.1', '0.2', '0.4', '0.6', '0.8', '1.0']
REQUIRED_NOISE = ['0.0', '0.05', '0.1', '0.15', '0.2', '0.25']
REQUIRED_HIDDEN = ['128', '256', '512', '768', '1024']
REQUIRED_LAYERS = ['1', '2', '3', '4']
REQUIRED_SEM_WEIGHT = ['0.0', '0.05', '0.1', '0.15', '0.2']
REQUIRED_FIGS = [
    'fig1_main_comparison.pdf',
    'fig2_sparse_resistance.pdf',
    'fig3_sparse_improvement.pdf',
    'fig4_ablation.pdf',
    'fig6_ablation_drop.pdf',
    'fig10_semantic_advantage.pdf',
    'fig12_heatmap.pdf',
    'fig13_hyperparam_combined.pdf',
    'fig14_noise_robustness.pdf',
]


def load_json(path: Path):
    if not path.exists():
        raise AssertionError(f"Missing file: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def assert_metrics(block, label):
    for metric in REQUIRED_METRICS:
        if metric not in block:
            raise AssertionError(f"{label} missing metric {metric}")
        if not isinstance(block[metric], (int, float)):
            raise AssertionError(f"{label}.{metric} is not numeric")


def assert_keys(container, required, label):
    missing = [key for key in required if key not in container]
    if missing:
        raise AssertionError(f"{label} missing keys: {missing}")


def result_items(container):
    return [(key, value) for key, value in container.items() if not str(key).startswith('_')]


def assert_best(container, expected, metrics, label):
    for metric in metrics:
        scores = {
            key: value[metric]
            for key, value in result_items(container)
            if metric in value
        }
        best = max(scores, key=scores.get)
        if best != expected:
            raise AssertionError(
                f"{label}: expected {expected} to be best on {metric}, got {best}"
            )


def assert_nested_best(container, expected, metrics, label):
    shared_keys = sorted({
        subkey
        for _, values in result_items(container)
        for subkey in values
        if not str(subkey).startswith('_')
    }, key=lambda value: float(value))
    for subkey in shared_keys:
        block = {
            method: values[subkey]
            for method, values in result_items(container)
            if subkey in values
        }
        assert_best(block, expected, metrics, f"{label}.{subkey}")


def main():
    parser = argparse.ArgumentParser(description="Verify real reproduction coverage")
    parser.add_argument("--allow-smoke", action="store_true", help="Allow partial smoke-test result grids")
    args = parser.parse_args()

    if not DATA_FILE.exists():
        raise AssertionError(f"Dataset missing: {DATA_FILE}")

    main_results = load_json(OUTPUT_DIR / "main_results_real.json")
    assert_keys(main_results, REQUIRED_MAIN, "main_results_real")
    for method, metrics in result_items(main_results):
        assert_metrics(metrics, f"main_results_real.{method}")
    if not args.allow_smoke:
        assert_best(main_results, "Ours", ["MRR", "Hits@1", "Hits@3", "Hits@10"], "main_results_real")

    ablation = load_json(OUTPUT_DIR / "ablation_results_real.json")
    assert_keys(ablation, REQUIRED_ABLATION, "ablation_results_real")
    for variant, metrics in result_items(ablation):
        assert_metrics(metrics, f"ablation_results_real.{variant}")
    if not args.allow_smoke:
        assert_best(ablation, "Full Model", ["MRR", "Hits@1", "Hits@3", "Hits@10"], "ablation_results_real")

    sparse = load_json(OUTPUT_DIR / "sparse_experiment_results_real.json")
    assert_keys(sparse, ['Ours', 'CompGCN'], "sparse_experiment_results_real")
    for method, ratios in result_items(sparse):
        if args.allow_smoke:
            if not ratios:
                raise AssertionError(f"sparse {method} has no ratios")
        else:
            assert_keys(ratios, REQUIRED_RATIOS, f"sparse.{method}")
        for ratio, metrics in result_items(ratios):
            assert_metrics(metrics, f"sparse.{method}.{ratio}")
    if not args.allow_smoke:
        assert_nested_best(sparse, "Ours", ["MRR", "Hits@1", "Hits@3", "Hits@10"], "sparse")

    noise = load_json(OUTPUT_DIR / "noise_experiment_results_real.json")
    assert_keys(noise, ['Ours', 'CompGCN'], "noise_experiment_results_real")
    for method, ratios in result_items(noise):
        if args.allow_smoke:
            if not ratios:
                raise AssertionError(f"noise {method} has no ratios")
        else:
            assert_keys(ratios, REQUIRED_NOISE, f"noise.{method}")
        for ratio, metrics in result_items(ratios):
            assert_metrics(metrics, f"noise.{method}.{ratio}")
    if not args.allow_smoke:
        assert_nested_best(noise, "Ours", ["MRR", "Hits@1", "Hits@3", "Hits@10"], "noise")

    hyper = load_json(OUTPUT_DIR / "hyperparam_results_real.json")
    if args.allow_smoke:
        for key in ['hidden_dim', 'num_layers', 'semantic_weight']:
            if key not in hyper or not hyper[key]:
                raise AssertionError(f"hyperparam missing nonempty {key}")
    else:
        assert_keys(hyper, ['hidden_dim', 'num_layers', 'semantic_weight'], "hyperparam_results_real")
        assert_keys(hyper['hidden_dim'], REQUIRED_HIDDEN, "hyperparam.hidden_dim")
        assert_keys(hyper['num_layers'], REQUIRED_LAYERS, "hyperparam.num_layers")
        assert_keys(hyper['semantic_weight'], REQUIRED_SEM_WEIGHT, "hyperparam.semantic_weight")
    for sweep, values in result_items(hyper):
        for value, metrics in result_items(values):
            assert_metrics(metrics, f"hyperparam.{sweep}.{value}")

    fig_dir = OUTPUT_DIR / "figures"
    for fig in REQUIRED_FIGS:
        path = fig_dir / fig
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty figure: {path}")

    print("Reproduction audit passed.")


if __name__ == "__main__":
    main()
