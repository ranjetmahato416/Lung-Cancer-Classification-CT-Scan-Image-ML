

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
import cv2
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator


class Visualiser:
    """
    Generates and saves all required plots and figures.
    """

    def __init__(self, config):
        """
        Args:
            config: Config instance.
        """
        self.cfg = config
        # Set a consistent visual style for all plots
        plt.rcParams.update({
            'font.family': 'DejaVu Sans',
            'axes.spines.top': False,
            'axes.spines.right': False,
        })

    def _save(self, filename: str, show: bool = False):
        """
        Save current figure to the plots directory.
        
        Args:
            filename: Name of the file to save
            show: If True, display the plot (default: False to prevent blocking)
        """
        # Ensure plots directory exists
        os.makedirs(self.cfg.PLOTS_DIR, exist_ok=True)
        
        path = os.path.join(self.cfg.PLOTS_DIR, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"[Visualiser] Saved: {path}")
        
        if show:
            plt.show()
        else:
            plt.close()  # Close the figure to free memory and prevent blocking

    def _load_image_safe(self, image_path):
        """
        Safely load an image using OpenCV (more robust than matplotlib).
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Image as RGB array or None if loading fails
        """
        try:
            # Try OpenCV first (handles corrupted files better)
            img = cv2.imread(image_path)
            if img is not None:
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img
        except Exception as e:
            print(f"[Visualiser] Warning: Could not load {image_path} with OpenCV: {e}")
        
        try:
            # Fallback to matplotlib
            img = mpimg.imread(image_path)
            return img
        except Exception as e:
            print(f"[Visualiser] Warning: Could not load {image_path} with matplotlib: {e}")
        
        return None

    # ── 1. Class Distribution ─────────────────────────────────────────────────

    def plot_class_distribution(self, class_counts: dict):
        """
        Bar chart showing number of images per class in each split.

        Args:
            class_counts: dict from DataLoader.get_class_counts()
                          e.g. {'train': {'adenocarcinoma': 700, ...}, ...}
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        splits  = ['train', 'valid', 'test']
        titles  = ['Training Set', 'Validation Set', 'Test Set']
        colours = ['#2196F3', '#4CAF50', '#FF9800']

        for ax, split, title, colour in zip(axes, splits, titles, colours):
            # Handle both dict formats (nested or flat)
            if split in class_counts:
                counts = class_counts[split]
            else:
                # If class_counts is flat (just one split)
                counts = class_counts
            
            classes = [c.replace('.', ' ').title() for c in counts.keys()]
            values  = list(counts.values())

            bars = ax.bar(classes, values, color=colour,
                          alpha=0.85, edgecolor='black', linewidth=0.5)

            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(values) * 0.02,
                    str(val),
                    ha='center', fontsize=11, fontweight='bold'
                )

            ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
            ax.set_ylabel('Number of Images', fontsize=11)
            ax.set_xlabel('Class', fontsize=11)
            ax.tick_params(axis='x', rotation=20)
            ax.set_ylim(0, max(values) * 1.25)
            ax.grid(axis='y', alpha=0.3)

        plt.suptitle('Chest CT-Scan Dataset — Class Distribution',
                     fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save('class_distribution.png')

    # ── 2. Sample Images ──────────────────────────────────────────────────────

    def plot_sample_images(self, samples_per_class: int = 4):
        """
        Grid of sample CT scan images — one row per class.

        Args:
            samples_per_class: Number of images to show per class.
        """
        class_folders = sorted([d for d in os.listdir(self.cfg.TRAIN_DIR) 
                               if os.path.isdir(os.path.join(self.cfg.TRAIN_DIR, d))])
        num_classes   = len(class_folders)
        
        if num_classes == 0:
            print("[Visualiser] No class folders found")
            return

        fig, axes = plt.subplots(
            num_classes, samples_per_class,
            figsize=(samples_per_class * 3, num_classes * 3)
        )
        
        # Handle case with single class
        if num_classes == 1:
            axes = axes.reshape(1, -1)

        for row_idx, class_name in enumerate(class_folders):
            class_path = os.path.join(self.cfg.TRAIN_DIR, class_name)
            if not os.path.isdir(class_path):
                continue

            # Get all valid image files
            all_images = []
            for f in os.listdir(class_path):
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                    img_path = os.path.join(class_path, f)
                    # Test if image can be loaded
                    test_img = self._load_image_safe(img_path)
                    if test_img is not None:
                        all_images.append(f)
            
            if len(all_images) == 0:
                print(f"[Visualiser] No valid images found in {class_name}")
                continue
                
            sample_images = random.sample(all_images, min(samples_per_class, len(all_images)))

            for col_idx in range(samples_per_class):
                ax = axes[row_idx, col_idx]
                
                if col_idx < len(sample_images):
                    img_name = sample_images[col_idx]
                    img_path = os.path.join(class_path, img_name)
                    img = self._load_image_safe(img_path)
                    
                    if img is not None:
                        ax.imshow(img)
                    else:
                        ax.text(0.5, 0.5, 'Invalid Image', ha='center', va='center')
                
                ax.axis('off')

                if col_idx == 0:
                    ax.set_ylabel(
                        class_name.replace('.', ' ').title(),
                        fontsize=11, fontweight='bold',
                        rotation=0, labelpad=110, va='center'
                    )
                if row_idx == 0 and col_idx < len(sample_images):
                    ax.set_title(f'Sample {col_idx + 1}', fontsize=10)

        plt.suptitle('Sample CT Scan Images — One Row per Class',
                     fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        self._save('sample_images.png')

    # ── 3. Augmentation Examples ──────────────────────────────────────────────

    def plot_augmentation_examples(self, filename: str = None, model_name: str = None):
        """
        Show one original image alongside 9 augmented versions of it.
        Visually explains what data augmentation does to the images.

        Args:
            filename: Optional custom filename (default: 'augmentation_examples.png')
            model_name: Optional model name for title (default: None)
        """
        # Pick the first image from the first class folder
        class_folders = sorted([d for d in os.listdir(self.cfg.TRAIN_DIR) 
                            if os.path.isdir(os.path.join(self.cfg.TRAIN_DIR, d))])
        if not class_folders:
            print("[Visualiser] No class folders found for augmentation examples")
            return
            
        first_class = class_folders[0]
        class_path  = os.path.join(self.cfg.TRAIN_DIR, first_class)
        
        # Find first valid image
        img_files = []
        for f in os.listdir(class_path):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                img_path = os.path.join(class_path, f)
                test_img = self._load_image_safe(img_path)
                if test_img is not None:
                    img_files.append(f)
                    break  # Just need one valid image
        
        if not img_files:
            print(f"[Visualiser] No valid images found in {class_path}")
            return
            
        img_name    = img_files[0]
        img_path    = os.path.join(class_path, img_name)

        try:
            img = load_img(img_path, target_size=(self.cfg.IMG_SIZE, self.cfg.IMG_SIZE))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)
        except Exception as e:
            print(f"[Visualiser] Error loading image for augmentation: {e}")
            return

        aug_gen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        fig, axes = plt.subplots(2, 5, figsize=(18, 7))
        axes = axes.flatten()

        # Show original first
        axes[0].imshow(img)
        axes[0].set_title('Original', fontsize=10, fontweight='bold')
        axes[0].axis('off')

        try:
            aug_iter = aug_gen.flow(img_array, batch_size=1)
            for i in range(1, 10):
                aug_img = next(aug_iter)[0].astype('uint8')
                axes[i].imshow(aug_img)
                axes[i].set_title(f'Augmented {i}', fontsize=10)
                axes[i].axis('off')
        except Exception as e:
            print(f"[Visualiser] Error generating augmentations: {e}")
            for i in range(1, 10):
                axes[i].text(0.5, 0.5, 'Error', ha='center', va='center')
                axes[i].axis('off')

        # Dynamic title based on model_name
        if model_name:
            title_text = f'Data Augmentation — {model_name.upper()}\nClass: {first_class.replace(".", " ").title()}'
        else:
            title_text = f'Data Augmentation — Class: {first_class.replace(".", " ").title()}'
        
        plt.suptitle(title_text, fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        # Use custom filename if provided, otherwise default
        if filename is None:
            filename = 'augmentation_examples.png'
        
        self._save(filename)
    # ── 4. Training Curves ────────────────────────────────────────────────────

    def plot_training_curves(self, history: dict, filename: str = None, model_name: str = None):
        """
        Accuracy and loss curves for training and validation across all epochs.
        A vertical line marks where Phase 1 ended and Phase 2 began.

        Args:
            history: Combined history dict from Trainer.train()
            filename: Optional custom filename (default: 'training_curves.png')
            model_name: Optional model name for title (default: None)
        """
        # Handle both dictionary and History object
        if hasattr(history, 'history'):
            history = history.history
            
        phase1_end   = history.get('phase1_end', 0)
        total_epochs = len(history['accuracy'])
        epochs_range = range(1, total_epochs + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Dynamic title based on model_name
        if model_name:
            title_text = f'{model_name.upper()} — Transfer Learning Training History\nLung Cancer CT Classification'
        else:
            title_text = 'ResNet50 Transfer Learning — Training History\nLung Cancer CT Classification'
        
        fig.suptitle(title_text, fontsize=14, fontweight='bold')

        # ── Accuracy plot ─────────────────────────────────────────────────────
        ax1.plot(epochs_range, history['accuracy'],
                color='#2196F3', linewidth=2, marker='o', markersize=3,
                label='Train Accuracy')
        ax1.plot(epochs_range, history['val_accuracy'],
                color='#FF5722', linewidth=2, marker='s', markersize=3,
                label='Validation Accuracy')

        if phase1_end and phase1_end > 0:
            ax1.axvline(x=phase1_end, color='green', linestyle='--',
                        alpha=0.7, linewidth=1.5,
                        label=f'Fine-tuning starts (epoch {phase1_end})')

        ax1.set_title('Model Accuracy', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('Accuracy', fontsize=11)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1.05])

        # ── Loss plot ─────────────────────────────────────────────────────────
        ax2.plot(epochs_range, history['loss'],
                color='#2196F3', linewidth=2, marker='o', markersize=3,
                label='Train Loss')
        ax2.plot(epochs_range, history['val_loss'],
                color='#FF5722', linewidth=2, marker='s', markersize=3,
                label='Validation Loss')

        if phase1_end and phase1_end > 0:
            ax2.axvline(x=phase1_end, color='green', linestyle='--',
                        alpha=0.7, linewidth=1.5,
                        label=f'Fine-tuning starts (epoch {phase1_end})')

        ax2.set_title('Model Loss', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('Loss', fontsize=11)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        
        # Use custom filename if provided, otherwise default
        if filename is None:
            filename = 'training_curves.png'
        
        self._save(filename)
        
    # ── 5. Confusion Matrix ───────────────────────────────────────────────────

    def plot_confusion_matrix(self, results: dict, filename: str = None, model_name: str = None):
        """
        Confusion matrix — both raw counts and normalised proportions.

        Args:
            results: dict from Evaluator.evaluate()
            filename: Optional custom filename (default: 'confusion_matrix.png')
            model_name: Optional model name for title (default: None)
        """
        cm      = results['confusion_matrix']
        cm_norm = results['cm_normalised']
        labels  = [c.replace('.', ' ').title()
                for c in results['class_labels']]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Dynamic title based on model_name
        if model_name:
            title_text = f'Confusion Matrix — {model_name.upper()}\nLung Cancer CT Classification'
        else:
            title_text = 'Confusion Matrix — Lung Cancer CT Classification\nResNet50 Transfer Learning'
        
        fig.suptitle(title_text, fontsize=14, fontweight='bold')

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels,
                    ax=ax1, linewidths=0.5,
                    cbar_kws={'label': 'Count'})
        ax1.set_title('Raw Counts', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Predicted Label', fontsize=11)
        ax1.set_ylabel('True Label', fontsize=11)
        ax1.tick_params(axis='x', rotation=20)
        ax1.tick_params(axis='y', rotation=0)

        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=labels, yticklabels=labels,
                    ax=ax2, linewidths=0.5, vmin=0, vmax=1,
                    cbar_kws={'label': 'Proportion'})
        ax2.set_title('Normalised (Row Proportions)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Predicted Label', fontsize=11)
        ax2.set_ylabel('True Label', fontsize=11)
        ax2.tick_params(axis='x', rotation=20)
        ax2.tick_params(axis='y', rotation=0)

        plt.tight_layout()
        
        # Use custom filename if provided, otherwise default
        if filename is None:
            filename = 'confusion_matrix.png'
        
        self._save(filename)

        # ── 6. Sample Predictions ─────────────────────────────────────────────────

    def plot_sample_predictions(self, results: dict, test_generator,
                                num_display: int = 12, filename: str = None, model_name: str = None):
        """
        Show sample test images with their predicted and true labels.
        Green border = correct prediction. Red border = incorrect.

        Args:
            results       : dict from Evaluator.evaluate()
            test_generator: test data generator (for file paths)
            num_display   : number of images to show
            filename      : Optional custom filename (default: 'sample_predictions.png')
            model_name    : Optional model name for title (default: None)
        """
        y_true       = results['y_true']
        y_pred       = results['y_pred']
        y_pred_probs = results['y_pred_probs']
        class_labels = results['class_labels']

        filepaths = test_generator.filepaths
        num_display = min(num_display, len(filepaths))
        indices   = random.sample(range(len(filepaths)), num_display)

        rows = (num_display + 3) // 4  # Ceiling division
        fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 4))
        
        # Handle single row case
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        axes = axes.flatten()

        for i, idx in enumerate(indices):
            try:
                img = load_img(filepaths[idx],
                            target_size=(self.cfg.IMG_SIZE,
                                        self.cfg.IMG_SIZE))
                true_label = class_labels[y_true[idx]]
                pred_label = class_labels[y_pred[idx]]
                confidence = y_pred_probs[idx][y_pred[idx]] * 100
                correct    = (y_true[idx] == y_pred[idx])

                axes[i].imshow(img)
                border_col = 'green' if correct else 'red'
                for spine in axes[i].spines.values():
                    spine.set_edgecolor(border_col)
                    spine.set_linewidth(4)

                title  = f"True: {true_label.replace('.', ' ').title()}\n"
                title += f"Pred: {pred_label.replace('.', ' ').title()} "
                title += f"({confidence:.1f}%)"
                axes[i].set_title(title, fontsize=8.5,
                                color='darkgreen' if correct else 'darkred')
                axes[i].axis('off')
            except Exception as e:
                print(f"[Visualiser] Error displaying prediction {i}: {e}")
                axes[i].text(0.5, 0.5, 'Error loading image', ha='center', va='center')
                axes[i].axis('off')
        
        # Hide any unused subplots
        for i in range(len(indices), len(axes)):
            axes[i].axis('off')

        # Dynamic title based on model_name
        if model_name:
            title = f'Sample Predictions — {model_name.upper()}\nGreen Border = Correct, Red = Incorrect'
        else:
            title = 'Sample Predictions — Green Border = Correct, Red = Incorrect'
        
        plt.suptitle(title, fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        # Use custom filename if provided, otherwise default
        if filename is None:
            filename = 'sample_predictions.png'
        
        self._save(filename)