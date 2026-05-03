"""
utils/helpers.py
────────────────────────────────────────────────────────────────
Small shared utility functions used across the project.

WHY THIS FILE:
    Functions needed by multiple modules go here rather than being
    duplicated in each file. DRY principle — Don't Repeat Yourself.

USAGE:
    from utils.helpers import set_seeds, print_banner, check_gpu
"""

import os
import random
import numpy as np
import tensorflow as tf


def set_seeds(seed: int = 42):
    """
    Set random seeds across Python, NumPy, and TensorFlow.

    WHY THIS MATTERS:
        Neural networks initialise weights randomly. Without fixed seeds,
        you get slightly different results each run, making it impossible
        to reproduce and compare experiments fairly.
        Fixed seeds → identical results every run → reproducible research.

    Args:
        seed: Integer seed value. 42 is a common convention.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[Utils] Random seeds set to {seed}")


def print_banner(text: str, width: int = 60):
    """
    Print a formatted banner for clear section separation in terminal output.

    Args:
        text : Text to display in the banner.
        width: Total width of the banner line.

    Example:
        print_banner("TRAINING PHASE 1")
        ============================================================
          TRAINING PHASE 1
        ============================================================
    """
    print("\n" + "=" * width)
    print(f"  {text}")
    print("=" * width + "\n")


def check_gpu():
    """
    Check if a GPU is available and print device information.

    Training on GPU is 10-50× faster than CPU for deep learning.
    If no GPU is found, training will still work but will be slow.
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[Utils] GPU available: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"  → {gpu.name}")
    else:
        print("[Utils] No GPU found — running on CPU.")
        print("  Tip: In VS Code, ensure CUDA and cuDNN are installed,")
        print("       or use Google Colab for free GPU access.")


def verify_dataset(config):
    """
    Verify the dataset directory structure is correct before training.

    Args:
        config: Config instance with TRAIN_DIR, VALID_DIR, TEST_DIR.

    Returns:
        True if all directories exist and contain images, False otherwise.
    """
    all_ok = True
    for split_name, directory in [('Train', config.TRAIN_DIR),
                                   ('Valid', config.VALID_DIR),
                                   ('Test',  config.TEST_DIR)]:
        if not os.path.exists(directory):
            print(f"[Utils] ✗ Missing: {directory}")
            all_ok = False
            continue

        class_dirs = [d for d in os.listdir(directory)
                      if os.path.isdir(os.path.join(directory, d))]
        if len(class_dirs) == 0:
            print(f"[Utils] ✗ No class folders in {directory}")
            all_ok = False
            continue

        total_images = 0
        for cls in class_dirs:
            cls_path = os.path.join(directory, cls)
            imgs = [f for f in os.listdir(cls_path)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_images += len(imgs)

        print(f"[Utils] ✓ {split_name:6s}: {len(class_dirs)} classes, "
              f"{total_images} images — {directory}")

    return all_ok


def format_metric(value: float, as_percent: bool = False) -> str:
    """
    Format a metric value for clean display.

    Args:
        value     : Float metric (e.g. 0.9345).
        as_percent: If True, return as percentage string.

    Returns:
        Formatted string. e.g. '93.45%' or '0.9345'
    """
    if as_percent:
        return f"{value * 100:.2f}%"
    return f"{value:.4f}"
