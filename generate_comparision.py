

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config.config import Config
from data.dataloader import DataLoader
from evaluation.evaluator import Evaluator
from evaluation.visualiser import Visualiser
from utils.helpers import set_seeds, print_banner, check_gpu


# Model registry for loading
MODEL_REGISTRY = {
    'resnet50': 'resnet50',
    'densenet121': 'densenet121',
    'efficientnet': 'efficientnet',
}


def load_and_evaluate_model(model_name: str, cfg: Config, test_gen):
    """
    Load an existing trained model and evaluate it.
    """
    print(f"  Loading {model_name.upper()}...")
    
    try:
        # Create evaluator for this model
        evaluator = Evaluator(cfg, model_name=model_name)
        
        # Load the best model (this will find the existing checkpoint)
        evaluator.load_best_model()
        
        # Evaluate on test set
        results = evaluator.evaluate(test_gen)
        
        print(f"  ✓ {model_name.upper()} accuracy: {results['test_accuracy']*100:.2f}%")
        
        return results
        
    except FileNotFoundError as e:
        print(f"  ✗ {model_name.upper()} model not found: {e}")
        return None
    except Exception as e:
        print(f"  ✗ Error loading {model_name.upper()}: {e}")
        return None


def plot_comparison_from_results(all_results: list, model_names: list, cfg: Config):
    """
    Generate comparison chart from already loaded results.
    """
    if len(all_results) == 0:
        print("[ERROR] No results to plot!")
        return
    
    n_models = len(all_results)
    colours = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0'][:n_models]

    # Get class labels from first result
    class_labels = all_results[0]['class_labels']
    display_labels = [c.replace('.', ' ').title() for c in class_labels]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Dynamic title
    model_titles = ' vs '.join([m.upper() for m in model_names])
    fig.suptitle(f'Model Comparison — Lung Cancer CT Classification\n{model_titles}',
                 fontsize=15, fontweight='bold')

    # ── Left: Overall accuracy ────────────────────────────────────────────────
    overall_accs = [r['test_accuracy'] * 100 for r in all_results]
    bars = axes[0].bar(
        [m.upper() for m in model_names],
        overall_accs,
        color=colours, alpha=0.85, edgecolor='black', linewidth=0.5
    )
    for bar, val in zip(bars, overall_accs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f'{val:.2f}%',
            ha='center', fontsize=12, fontweight='bold'
        )
    axes[0].set_title('Overall Test Accuracy', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis='y', alpha=0.3)

    # ── Right: Per-class recall ───────────────────────────────────────────────
    x = np.arange(len(class_labels))
    width = 0.8 / n_models

    for i, (model_name, results, colour) in enumerate(
            zip(model_names, all_results, colours)):
        recalls = [
            results['report_dict'][cls]['recall'] * 100
            for cls in class_labels
        ]
        offset = (i - n_models / 2 + 0.5) * width
        bars2 = axes[1].bar(x + offset, recalls, width,
                              label=model_name.upper(),
                              color=colour, alpha=0.85,
                              edgecolor='black', linewidth=0.5)
        for bar, val in zip(bars2, recalls):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{val:.0f}%',
                ha='center', fontsize=8, fontweight='bold'
            )

    axes[1].set_title('Per-Class Recall (Sensitivity)', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(display_labels, fontsize=10)
    axes[1].set_ylabel('Recall (%)', fontsize=12)
    axes[1].set_ylim(0, 120)
    axes[1].legend(fontsize=11)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(cfg.PLOTS_DIR, 'model_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n[Compare] Comparison chart saved to: {path}")


def save_comparison_csv_from_results(all_results: list, model_names: list, cfg: Config):
    """Save comparison results to CSV."""
    import csv
    from datetime import datetime
    
    path = os.path.join(cfg.LOGS_DIR, 'model_comparison.csv')

    rows = []
    for model_name, results in zip(model_names, all_results):
        row = {
            'Model': model_name.upper(),
            'Test Accuracy': f"{results['test_accuracy']*100:.2f}%",
            'Test Loss': f"{results['test_loss']:.4f}",
            'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        for cls in results['class_labels']:
            display = cls.replace('.', '_')
            row[f'{display}_recall'] = f"{results['report_dict'][cls]['recall']*100:.2f}%"
            row[f'{display}_precision'] = f"{results['report_dict'][cls]['precision']*100:.2f}%"
            row[f'{display}_f1'] = f"{results['report_dict'][cls]['f1-score']*100:.2f}%"
        rows.append(row)

    try:
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Compare] Comparison CSV → {path}")
    except Exception as e:
        print(f"[Compare] Could not save CSV: {e}")


def print_final_summary_from_results(all_results: list, model_names: list):
    """Print a clean comparison table."""
    print(f"\n{'='*70}")
    print(f"  FINAL COMPARISON SUMMARY")
    print(f"{'='*70}")

    # Header
    header = f"  {'Metric':<35}"
    for name in model_names:
        header += f" {name.upper():<15}"
    print(header)
    print(f"  {'-'*68}")

    # Overall accuracy
    line = f"  {'Overall Test Accuracy':<35}"
    for r in all_results:
        line += f" {r['test_accuracy']*100:>6.2f}%        "
    print(line)

    # Test loss
    line = f"  {'Test Loss':<35}"
    for r in all_results:
        line += f" {r['test_loss']:>8.4f}       "
    print(line)

    # Per-class recall
    print(f"\n  Per-Class Recall:")
    for cls in all_results[0]['class_labels']:
        display = cls.replace('.', ' ').title()
        line = f"    {display:<33}"
        for r in all_results:
            val = r['report_dict'][cls]['recall'] * 100
            line += f" {val:>6.1f}%        "
        print(line)

    # Winner
    best_idx = max(range(len(all_results)),
                    key=lambda i: all_results[i]['test_accuracy'])
    best_name = model_names[best_idx].upper()
    best_acc = all_results[best_idx]['test_accuracy'] * 100
    print(f"\n  BEST MODEL: {best_name} ({best_acc:.2f}%)")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Generate comparison chart from existing trained models.')
    parser.add_argument(
        '--models', nargs='+',
        default=['resnet50', 'densenet121', 'efficientnet'],
        choices=['resnet50', 'densenet121', 'efficientnet'],
        help='Which models to include in comparison'
    )
    args = parser.parse_args()

    model_names = [m.lower() for m in args.models]

    print_banner("MODEL COMPARISON (LOADING EXISTING MODELS)")
    print(f"  Models to compare: {[m.upper() for m in model_names]}")
    print("  (No training will be performed)\n")

    # Load configuration
    cfg = Config()
    set_seeds(cfg.SEED)
    check_gpu()

    # Load test data (using first model for data loader - same for all)
    print_banner("LOADING TEST DATASET")
    loader = DataLoader(cfg, model_name=model_names[0])
    _, _, test_gen = loader.get_generators()

    # Evaluate each model
    print_banner("EVALUATING EXISTING MODELS")
    all_results = []
    successful_models = []

    for model_name in model_names:
        results = load_and_evaluate_model(model_name, cfg, test_gen)
        if results is not None:
            all_results.append(results)
            successful_models.append(model_name)
        
        # Reset test generator for next model
        _, _, test_gen = loader.get_generators()

    if len(all_results) < 2:
        print(f"\n[WARNING] Only {len(all_results)} model(s) found. Need at least 2 for comparison.")
        if len(all_results) == 1:
            print(f"  Available model: {successful_models[0].upper()}")
            print(f"  Accuracy: {all_results[0]['test_accuracy']*100:.2f}%")
        return

    # Generate comparison outputs
    print_banner("GENERATING COMPARISON CHART")
    plot_comparison_from_results(all_results, successful_models, cfg)
    save_comparison_csv_from_results(all_results, successful_models, cfg)
    print_final_summary_from_results(all_results, successful_models)

    # Also generate confusion matrices for each model
    print_banner("GENERATING CONFUSION MATRICES")
    vis = Visualiser(cfg)
    for model_name, results in zip(successful_models, all_results):
        vis.plot_confusion_matrix(
            results,
            filename=f'confusion_matrix_{model_name}.png',
            model_name=model_name.upper()
        )
        print(f"  Saved confusion matrix for {model_name.upper()}")

    print_banner("ALL DONE")
    print(f"  Comparison chart: {cfg.PLOTS_DIR}/model_comparison.png")
    print(f"  CSV report: {cfg.LOGS_DIR}/model_comparison.csv")
    print(f"  Confusion matrices: {cfg.PLOTS_DIR}/confusion_matrix_*.png")


if __name__ == '__main__':
    main()