"""
evaluate.py — Evaluate a trained model on the test set.

HOW TO RUN:
    python evaluate.py                          # evaluates ResNet50 (default)
    python evaluate.py --model densenet121      # evaluates DenseNet121
    python evaluate.py --model inceptionv3      # evaluates InceptionV3
"""
import sys
import argparse
from pathlib import Path
from config.config import Config
from data.dataloader import DataLoader
from evaluation.evaluator import Evaluator
from evaluation.visualiser import Visualiser
from utils.helpers import set_seeds, print_banner, check_gpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet50', 'densenet121', 'efficientnet'],
                        help='Which model to evaluate')
    args = parser.parse_args()

    print_banner(f"EVALUATION — {args.model.upper()}")
    cfg = Config()
    
    # CRITICAL: Set model name in config
    cfg.MODEL_NAME = args.model
    
    # Update image size based on model
    if args.model == 'inceptionv3':
        cfg.IMG_SIZE = 299
    else:
        cfg.IMG_SIZE = 224
    
    # Set model save path
    if isinstance(cfg.CHECKPOINTS_DIR, str):
        cfg.CHECKPOINTS_DIR = Path(cfg.CHECKPOINTS_DIR)
    cfg.MODEL_SAVE_PATH = cfg.CHECKPOINTS_DIR / f'best_{args.model}.keras'
    
    set_seeds(cfg.SEED)
    check_gpu()

    print_banner("LOADING TEST DATASET")
    # CRITICAL: Pass model_name to DataLoader
    loader = DataLoader(cfg, model_name=args.model)  # ← KEY CHANGE
    _, _, test_gen = loader.get_generators()

    print_banner("RUNNING EVALUATION")
    evaluator = Evaluator(cfg, model_name=args.model)
    
    # Load the correct model
    evaluator.load_best_model()
    
    results = evaluator.evaluate(test_gen)

    print_banner("GENERATING PLOTS")
    vis = Visualiser(cfg)
    
    vis.plot_confusion_matrix(
        results, 
        filename=f'confusion_matrix_{args.model}.png',
        model_name=args.model
    )

    vis.plot_sample_predictions(
        results, 
        test_gen,
        filename=f'sample_predictions_{args.model}.png',
        model_name=args.model
    )

    print_banner("EVALUATION COMPLETE")
    print(f"  Model         : {args.model.upper()}")
    print(f"  Test Accuracy : {results['test_accuracy']*100:.2f}%")
    print(f"  Test Loss     : {results['test_loss']:.4f}")
    print(f"  Plots saved   : {cfg.PLOTS_DIR}\n")


if __name__ == '__main__':
    main()