
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from config.config import Config
from data.dataloader import DataLoader
from models.efficientnet_model import EfficientNetModel
from models.resnet50_model import LungCancerModel
from models.densenet_model import DenseNetModel
from training.trainer import Trainer
from evaluation.evaluator import Evaluator
from evaluation.visualiser import Visualiser
from utils.helpers import set_seeds, print_banner, check_gpu, verify_dataset


# Registry: model_name → model class
MODEL_REGISTRY = {
    'resnet50'   : LungCancerModel,
    'densenet121': DenseNetModel,
    # 'inceptionv3': InceptionV3Model,
    'efficientnet': EfficientNetModel,
}


def run_single_model(model_name: str, cfg: Config,
                     vis: Visualiser):
    """
    Full train + evaluate pipeline for one model.
    Returns (results_dict, history_dict).
    """
    print_banner(f"MODEL: {model_name.upper()}")

    # ── Create DataLoader with correct preprocessing for this model ───────────
    # THIS IS THE KEY FIX: each model gets its own preprocess_input function.
    # ResNet50 / DenseNet121 → mean subtraction
    # InceptionV3            → scale to [-1, 1]
    loader = DataLoader(cfg, model_name=model_name)
    train_gen, valid_gen, test_gen = loader.get_generators()

    # ── Compute class weights (shared formula, model-agnostic) ───────────────
    # if class_weights is None and cfg.USE_CLASS_WEIGHTS:
    #     class_weights = loader.compute_class_weights(train_gen)
    class_weights = None
    if cfg.USE_CLASS_WEIGHTS:
        class_weights = loader.compute_class_weights(train_gen)

    print("\n[DEBUG] Final class weights used:", class_weights)
    # ── Build model ───────────────────────────────────────────────────────────
    ModelClass = MODEL_REGISTRY[model_name]
    model_obj  = ModelClass(cfg)

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = Trainer(
        config=cfg,
        model_obj=model_obj,
        train_gen=train_gen,
        valid_gen=valid_gen,
        model_name=model_name,
        class_weights=class_weights
    )
    history = trainer.train()

    # ── Plot training curves ──────────────────────────────────────────────────
    vis.plot_training_curves(
        history,        
        filename=f'training_curves_{model_name}.png',
        model_name=model_name)

    # ── Evaluate on test set ──────────────────────────────────────────────────
    # Need fresh test generator (reset ensures alignment with true labels)
    _, _, test_gen = loader.get_generators()

    evaluator = Evaluator(cfg, model_name=model_name)
    results   = evaluator.evaluate(test_gen)

    vis.plot_confusion_matrix(
        results,        
        filename=f'confusion_matrix_{model_name}.png',
        model_name=model_name
    )

    return results, history


def plot_comparison(all_results: list, all_histories: list,
                    model_names: list, cfg: Config):
    """
    Side-by-side bar chart comparing all models on:
    - Overall test accuracy
    - Per-class recall (sensitivity) for each of 4 classes
    """
    # Debug: Print what we're plotting
    print(f"\n[DEBUG] Plotting comparison for {len(all_results)} models: {model_names}")
    
    n_models = len(all_results)
    if n_models == 0:
        print("[WARNING] No results to plot!")
        return
    
    colours = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0'][:n_models]

    class_labels = all_results[0]['class_labels']
    display_labels = [c.replace('.', ' ').title() for c in class_labels]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Dynamic title based on models being compared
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
    
    print(f"[Compare] Comparison chart saved to: {path}")

def save_comparison_csv(all_results: list, model_names: list, cfg: Config):
    """Save comparison results to CSV for record-keeping."""
    import csv, datetime
    path = os.path.join(cfg.LOGS_DIR, 'model_comparison.csv')

    rows = []
    for model_name, results in zip(model_names, all_results):
        row = {
            'Model'        : model_name.upper(),
            'Test Accuracy': f"{results['test_accuracy']*100:.2f}%",
            'Test Loss'    : f"{results['test_loss']:.4f}",
            'Timestamp'    : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        for cls in results['class_labels']:
            display = cls.replace('.', '_')
            row[f'{display}_recall'] = \
                f"{results['report_dict'][cls]['recall']*100:.2f}%"
            row[f'{display}_precision'] = \
                f"{results['report_dict'][cls]['precision']*100:.2f}%"
            row[f'{display}_f1'] = \
                f"{results['report_dict'][cls]['f1-score']*100:.2f}%"
        rows.append(row)

    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Compare] Comparison CSV → {path}")


def print_final_summary(all_results: list, model_names: list):
    """Print a clean comparison table to terminal."""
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
    best_idx  = max(range(len(all_results)),
                    key=lambda i: all_results[i]['test_accuracy'])
    best_name = model_names[best_idx].upper()
    best_acc  = all_results[best_idx]['test_accuracy'] * 100
    print(f"\n  BEST MODEL: {best_name} ({best_acc:.2f}%)")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Train and compare lung cancer classification models.')
    parser.add_argument(
        '--models', nargs='+',
        default=['resnet50', 'densenet121', 'efficientnet'],
        choices=list(MODEL_REGISTRY.keys()),
        help='Which models to train and compare'
    )
    args = parser.parse_args()

    model_names = [m.lower() for m in args.models]

    print_banner("LUNG CANCER CT — MODEL COMPARISON")
    print(f"  Models to train: {[m.upper() for m in model_names]}")

    cfg = Config()
    print(cfg)
    set_seeds(cfg.SEED)
    check_gpu()

    print_banner("VERIFYING DATASET")
    if not verify_dataset(cfg):
        print("[ERROR] Dataset not found. Place images in data/raw/")
        sys.exit(1)

    # Dataset visualisations (once, not per model)
    print_banner("DATASET VISUALISATIONS")
    # Use ResNet50 loader just for visualisation — preprocessing doesn't affect plots
    vis_loader = DataLoader(cfg, model_name='resnet50')
    vis = Visualiser(cfg)
    vis.plot_class_distribution(vis_loader.get_class_counts())
    vis.plot_sample_images()
    vis.plot_augmentation_examples(filename='augmentation_examples.png',
        model_name=None)  # No model name needed for augmentation examples, as it's just showing the effect of augmentations without preprocessing

    # ── Train each model ──────────────────────────────────────────────────────
    all_results   = []
    all_histories = []

    for model_name in model_names:
        results, history = run_single_model(model_name, cfg, vis)
        all_results.append(results)
        all_histories.append(history)

    # ── Generate comparison outputs ───────────────────────────────────────────
    print_banner("GENERATING COMPARISON")
    plot_comparison(all_results, all_histories, model_names, cfg)
    save_comparison_csv(all_results, model_names, cfg)
    print_final_summary(all_results, model_names)

    print_banner("ALL DONE")
    print(f"  Plots     → {cfg.PLOTS_DIR}")
    print(f"  Logs      → {cfg.LOGS_DIR}")
    print(f"  Models    → {cfg.CHECKPOINTS_DIR}\n")


if __name__ == '__main__':
    main()
