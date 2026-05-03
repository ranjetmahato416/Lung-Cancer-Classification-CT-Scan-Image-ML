"""
train.py — Train a specific model (ResNet50, DenseNet121, or InceptionV3).

HOW TO RUN:
    python train.py                          # trains ResNet50 (default)
    python train.py --model densenet121      # trains DenseNet121
    python train.py --model inceptionv3      # trains InceptionV3
"""
import sys
import argparse
from config.config import Config
from data.dataloader import DataLoader
from models.resnet50_model import LungCancerModel
from training.trainer import Trainer
from evaluation.visualiser import Visualiser
from utils.helpers import set_seeds, print_banner, check_gpu, verify_dataset


def main():
    # Add argument parser for model selection
    parser = argparse.ArgumentParser(description='Train a lung cancer classification model')
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet50', 'densenet121', 'efficientnet'],
                        help='Model architecture to train')
    args = parser.parse_args()
    
    print_banner(f"LUNG CANCER CT — {args.model.upper()} TRAINING")
    cfg = Config()
    
    # CRITICAL: Set model name in config
    cfg.MODEL_NAME = args.model
    
    # Update image size based on model
    if args.model == 'inceptionv3':
        cfg.IMG_SIZE = 299  # InceptionV3 uses 299x299
    else:
        cfg.IMG_SIZE = 224  # ResNet50 and DenseNet121 use 224x224
    
    # Set model save path
    from pathlib import Path
    if isinstance(cfg.CHECKPOINTS_DIR, str):
        cfg.CHECKPOINTS_DIR = Path(cfg.CHECKPOINTS_DIR)
    cfg.MODEL_SAVE_PATH = cfg.CHECKPOINTS_DIR / f'best_{args.model}.keras'
    
    print(cfg)
    set_seeds(cfg.SEED)
    check_gpu()

    print_banner("VERIFYING DATASET")
    if not verify_dataset(cfg):
        print("\n[ERROR] Dataset not found. Place data in data/raw/")
        sys.exit(1)

    print_banner("LOADING DATASET")
    # CRITICAL: Pass model_name to DataLoader
    loader = DataLoader(cfg, model_name=args.model)  # ← KEY CHANGE
    class_counts = loader.get_class_counts()
    train_gen, valid_gen, test_gen = loader.get_generators()

    # Compute class weights to fix imbalance issue
    class_weights = None
    if cfg.USE_CLASS_WEIGHTS:
        class_weights = loader.compute_class_weights(train_gen)

    print_banner("DATASET VISUALISATIONS")
    vis = Visualiser(cfg)
    vis.plot_class_distribution(class_counts)
    vis.plot_sample_images()
    vis.plot_augmentation_examples(filename=f'augmentation_examples_{args.model}.png',
    model_name=args.model)

    print_banner(f"BUILDING {args.model.upper()} MODEL")
    lc_model = LungCancerModel(cfg)
    lc_model.build().summary()

    print_banner("TRAINING")
    trainer = Trainer(cfg, lc_model, train_gen, valid_gen,
                      model_name=args.model, class_weights=class_weights)
    history = trainer.train()

    print_banner("TRAINING CURVES")
    # Use model-specific filename
    vis.plot_training_curves(history, 
                            filename=f'training_curves_{args.model}.png',
                            title_suffix=args.model.upper())

    print_banner("TRAINING COMPLETE")
    print(f"  Model saved to : {cfg.MODEL_SAVE_PATH}")
    print(f"  Next step      : python evaluate.py --model {args.model}")
    print(f"  Or compare     : python compare_models.py\n")


if __name__ == '__main__':
    main()