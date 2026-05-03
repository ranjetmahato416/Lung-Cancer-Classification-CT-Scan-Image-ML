

import argparse
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tensorflow import keras
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from config.config import Config
from utils.helpers import print_banner


def predict_single_image(image_path: str, config: Config) -> dict:
    """
    Load a single CT scan image and predict its lung cancer type.

    Args:
        image_path: Full path to the image file (.jpg or .png).
        config    : Config instance.

    Returns:
        dict with keys:
            'predicted_class'  : Class name (string)
            'confidence'       : Confidence percentage (float)
            'all_probabilities': Dict of {class_name: probability}
    """

    # ── Validate image file ───────────────────────────────────────────────────
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    valid_extensions = ('.jpg', '.jpeg', '.png')
    if not image_path.lower().endswith(valid_extensions):
        raise ValueError(f"Unsupported file type. Use: {valid_extensions}")

    # ── Load and preprocess the image ─────────────────────────────────────────
    print(f"\n[Predict] Loading image: {image_path}")

    img = load_img(
        image_path,
        target_size=(config.IMG_SIZE, config.IMG_SIZE)
        # Resize to 224×224 — same size as training images.
        # load_img handles JPEG, PNG, BMP automatically.
    )

    img_array = img_to_array(img)
    # Convert PIL Image object → NumPy array.
    # Shape: (224, 224, 3) — height × width × RGB channels.

    img_array = img_array / 255.0
    # Normalise pixel values from 0–255 to 0.0–1.0.
    # MUST match the preprocessing used during training
    # (we used rescale=1/255 in ImageDataGenerator).

    img_array = np.expand_dims(img_array, axis=0)
    # Add a batch dimension: (224, 224, 3) → (1, 224, 224, 3).
    # The model expects input shape (batch_size, height, width, channels).
    # Even for a single image, we need batch_size=1.

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[Predict] Loading model from: {config.MODEL_SAVE_PATH}")
    model = keras.models.load_model(config.MODEL_SAVE_PATH)

    # ── Run prediction ────────────────────────────────────────────────────────
    probabilities = model.predict(img_array, verbose=0)
    # Returns shape (1, 4) — one row, four class probabilities.
    # verbose=0 suppresses the progress bar (not needed for a single image).

    probabilities = probabilities[0]
    # Remove batch dimension: (1, 4) → (4,)
    # Now probabilities[0] = P(adenocarcinoma), [1] = P(large cell), etc.

    predicted_idx   = np.argmax(probabilities)
    # Index of the class with highest probability.

    predicted_class = config.CLASS_NAMES[predicted_idx]
    confidence      = probabilities[predicted_idx] * 100

    # Build a dict of all class probabilities for display
    all_probs = {
        name: prob * 100
        for name, prob in zip(config.CLASS_NAMES, probabilities)
    }

    return {
        'predicted_class'  : predicted_class,
        'confidence'       : confidence,
        'all_probabilities': all_probs,
        'image_path'       : image_path,
        'img_array_display': img_to_array(img).astype('uint8')
    }


def display_prediction(result: dict, config: Config):
    """
    Print and plot the prediction results.

    Args:
        result : Output from predict_single_image().
        config : Config instance.
    """
    # ── Print to terminal ─────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("  PREDICTION RESULT")
    print("="*55)
    print(f"  Image           : {os.path.basename(result['image_path'])}")
    print(f"  Predicted Class : {result['predicted_class'].replace('.', ' ').title()}")
    print(f"  Confidence      : {result['confidence']:.2f}%")
    print("\n  All class probabilities:")
    for cls, prob in result['all_probabilities'].items():
        bar = '█' * int(prob / 5)  # Simple ASCII bar chart
        print(f"  {cls:<32} {prob:5.1f}%  {bar}")
    print("="*55 + "\n")

    # ── Plot image + probability bar chart ────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: display the CT scan image
    ax1.imshow(result['img_array_display'])
    ax1.set_title(
        f"Predicted: {result['predicted_class'].replace('.', ' ').title()}\n"
        f"Confidence: {result['confidence']:.1f}%",
        fontsize=13, fontweight='bold',
        color='darkgreen' if result['confidence'] > 70 else 'darkorange'
    )
    ax1.axis('off')

    # Right: horizontal bar chart of all class probabilities
    classes = [c.replace('.', ' ').title()
               for c in result['all_probabilities'].keys()]
    probs   = list(result['all_probabilities'].values())

    # Colour the predicted class bar differently
    colours = [
        '#2196F3' if c == result['predicted_class'].replace('.', ' ').title()
        else '#B0BEC5'
        for c in classes
    ]

    bars = ax2.barh(classes, probs, color=colours,
                    edgecolor='black', linewidth=0.5)

    # Add probability labels on each bar
    for bar, prob in zip(bars, probs):
        ax2.text(
            bar.get_width() + 0.5,              # x: just past the end of the bar
            bar.get_y() + bar.get_height() / 2, # y: centre of the bar
            f'{prob:.1f}%',
            va='center', fontsize=11
        )

    ax2.set_xlabel('Probability (%)', fontsize=11)
    ax2.set_title('Class Probabilities', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, 115)  # Extra room for labels
    ax2.grid(axis='x', alpha=0.3)

    # Legend patch for predicted class
    predicted_patch = mpatches.Patch(color='#2196F3', label='Predicted class')
    ax2.legend(handles=[predicted_patch], fontsize=10)

    plt.suptitle('Lung Cancer CT Scan — Prediction',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save plot
    output_path = os.path.join(config.PLOTS_DIR, 'single_prediction.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[Predict] Prediction plot saved to: {output_path}")
    plt.show()


def main():
    """
    Parse command-line arguments and run prediction.
    """
    # ── Argument parser ───────────────────────────────────────────────────────
    # argparse handles command-line arguments like --image
    # Usage: python predict.py --image path/to/scan.jpg
    parser = argparse.ArgumentParser(
        description='Predict lung cancer type from a CT scan image.'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to the CT scan image file (.jpg or .png)'
    )
    args = parser.parse_args()

    print_banner("LUNG CANCER CT SCAN — PREDICTION")

    cfg = Config()

    # Check model exists
    if not os.path.exists(cfg.MODEL_SAVE_PATH):
        print(f"\n[ERROR] No trained model found at: {cfg.MODEL_SAVE_PATH}")
        print("  Please run: python train.py  first.")
        sys.exit(1)

    # Run prediction
    try:
        result = predict_single_image(args.image, cfg)
        display_prediction(result, cfg)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Prediction failed: {e}")
        raise


if __name__ == '__main__':
    main()
