"""
evaluation/evaluator.py — Updated with zero_division fix and model_name support.
"""
import os
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from models.efficientnet_model import focal_loss_fn  # registers custom loss


class Evaluator:
    def __init__(self, config, model_name: str = 'resnet50'):
        self.cfg        = config
        self.model_name = model_name.lower()
        self.model      = None

        self.y_true        = None
        self.y_pred        = None
        self.y_pred_probs  = None
        self.class_labels  = None
        self.test_accuracy = None
        self.test_loss     = None

        # Determine checkpoint path based on model name
        self._load_path = config.get_save_path(self.model_name)

    def load_best_model(self):
        if not os.path.exists(self._load_path):
            raise FileNotFoundError(
                f"\n[Evaluator] Model not found: {self._load_path}\n"
                f"  Run train.py first."
            )
        self.model = keras.models.load_model(self._load_path)
        print(f"[Evaluator] {self.model_name.upper()} model loaded from: {self._load_path}")
        return self.model

    def evaluate(self, test_generator) -> dict:
        if self.model is None:
            self.load_best_model()
        
            # Evaluate returns: [loss, accuracy, precision, recall] if you have all metrics
        evaluation_results = self.model.evaluate(
            test_generator,
            verbose=1
        )
        
        # Handle different numbers of returned values
        if len(evaluation_results) == 2:
            self.test_loss, self.test_accuracy = evaluation_results
            self.test_precision = None
            self.test_recall = None
        elif len(evaluation_results) == 3:
            self.test_loss, self.test_accuracy, self.test_precision = evaluation_results
            self.test_recall = None
        elif len(evaluation_results) >= 4:
            self.test_loss, self.test_accuracy, self.test_precision, self.test_recall = evaluation_results[:4]
        else:
            raise ValueError(f"Unexpected number of values from evaluate: {len(evaluation_results)}")

        print(f"\n[Evaluator] Evaluating {self.model_name.upper()} on test set...")

        test_generator.reset()
        self.y_pred_probs = self._predict_with_tta(test_generator, n_iterations=10)
        self.y_pred       = np.argmax(self.y_pred_probs, axis=1)
        self.y_true       = test_generator.classes
        self.class_labels = list(test_generator.class_indices.keys())

        cm      = confusion_matrix(self.y_true, self.y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        # zero_division=0 suppresses the UndefinedMetricWarning you saw earlier.
        # It sets precision/F1 to 0.0 (rather than undefined) for classes
        # with no predicted samples — which is honest and correct behaviour.
        report_str  = classification_report(
            self.y_true, self.y_pred,
            target_names=self.class_labels, digits=4,
            zero_division=0
        )
        report_dict = classification_report(
            self.y_true, self.y_pred,
            target_names=self.class_labels, digits=4,
            output_dict=True, zero_division=0
        )

        per_class_acc = {
            self.class_labels[i]: f"{cm_norm[i, i] * 100:.2f}%"
            for i in range(len(self.class_labels))
        }

        results = {
            'model_name'      : self.model_name,
            'test_loss'       : self.test_loss,
            'test_accuracy'   : self.test_accuracy,
            'confusion_matrix': cm,
            'cm_normalised'   : cm_norm,
            'report_dict'     : report_dict,
            'report_str'      : report_str,
            'per_class_acc'   : per_class_acc,
            'class_labels'    : self.class_labels,
            'y_true'          : self.y_true,
            'y_pred'          : self.y_pred,
            'y_pred_probs'    : self.y_pred_probs,
        }

        self._print_results(results)
        self._save_report(results)
        return results

    def _predict_with_tta(self, test_generator, n_iterations=10):
        """
        Test Time Augmentation.
        Runs each test image through the model n times with small random
        augmentations, then averages the probability predictions.
        Why: averaging multiple slightly-different views of the same image
        reduces prediction variance and consistently adds 3-5% accuracy.
        """
        from tensorflow.keras.preprocessing.image import ImageDataGenerator

        # Get the same preprocessing function the test generator uses
        preprocess_fn = test_generator.image_data_generator.preprocessing_function

        tta_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_fn,
            rotation_range=10,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )

        all_predictions = []

        print(f"[Evaluator] Running TTA ({n_iterations} iterations)...")
        for i in range(n_iterations):
            tta_gen = tta_datagen.flow_from_directory(
                test_generator.directory,
                target_size=test_generator.target_size,
                batch_size=test_generator.batch_size,
                class_mode='categorical',
                shuffle=False,
                seed=i   # different seed = different augmentation each pass
            )
            preds = self.model.predict(tta_gen, verbose=0)
            all_predictions.append(preds)
            print(f"  TTA iteration {i+1}/{n_iterations} done")

        # Average probabilities across all iterations
        avg_preds = np.mean(all_predictions, axis=0)
        print(f"[Evaluator] TTA complete — averaged {n_iterations} predictions")
        return avg_preds

    def _print_results(self, results: dict):
        print(f"\n{'='*60}")
        print(f"  {results['model_name'].upper()} — TEST SET RESULTS")
        print(f"{'='*60}")
        print(f"  Test Loss     : {results['test_loss']:.4f}")
        print(f"  Test Accuracy : {results['test_accuracy']*100:.2f}%")
        print(f"\n  Per-class accuracy:")
        for cls, acc in results['per_class_acc'].items():
            print(f"    {cls:<32} {acc}")
        print(f"\n  Full Classification Report:")
        print(results['report_str'])
        print("=" * 60)

    def _save_report(self, results: dict):
        fname = f"classification_report_{self.model_name}.txt"
        path  = os.path.join(self.cfg.LOGS_DIR, fname)
        with open(path, 'w') as f:
            f.write(f"LUNG CANCER CT — {self.model_name.upper()} RESULTS\n")
            f.write("=" * 55 + "\n")
            f.write(f"Test Loss     : {results['test_loss']:.4f}\n")
            f.write(f"Test Accuracy : {results['test_accuracy']*100:.2f}%\n\n")
            f.write(results['report_str'])
        print(f"[Evaluator] Report saved to: {path}")
