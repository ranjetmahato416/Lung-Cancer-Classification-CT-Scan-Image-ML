"""
training/trainer.py
────────────────────────────────────────────────────────────────
Two-phase training pipeline. Works with all three models:
ResNet50, DenseNet121, InceptionV3.
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from models.callbacks import get_callbacks


class Trainer:
    def __init__(self, config, model_obj, train_gen, valid_gen,
                 model_name: str = 'resnet50', class_weights: dict = None):
        """
        Args:
            config       : Config instance.
            model_obj    : Any model class with build() and prepare_fine_tuning().
            train_gen    : Training generator.
            valid_gen    : Validation generator.
            model_name   : 'resnet50', 'densenet121', or 'inceptionv3'.
            class_weights: Pre-computed class weights. If None, computed here.
        """
        self.cfg          = config
        self.model_obj    = model_obj
        self.train_gen    = train_gen
        self.valid_gen    = valid_gen
        self.model_name   = model_name.lower()
        self.class_weights = class_weights
        self._save_path   = config.get_save_path(model_name)

        self.history_phase1 = None
        self.history_phase2 = None

    def train(self) -> dict:
        tf.random.set_seed(self.cfg.SEED)
        np.random.seed(self.cfg.SEED)

        keras_model = self.model_obj.build()

        # Compute class weights if not provided
        if self.cfg.USE_CLASS_WEIGHTS and self.class_weights is None:
            self.class_weights = self._compute_class_weights()

        cw_str = {k: f"{v:.2f}" for k, v in self.class_weights.items()} \
                  if self.class_weights else "None"
        print(f"\n[Trainer] Class weights: {cw_str}")

        # ── Phase 1 ───────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  PHASE 1 — {self.model_name.upper()} — Feature Extraction")
        print(f"  Base frozen | LR={self.cfg.LEARNING_RATE}")
        print(f"{'='*60}\n")

        cb1 = get_callbacks(self.cfg, phase=1,
                            save_path=self._save_path,
                            model_name=self.model_name)

        self.history_phase1 = keras_model.fit(
            self.train_gen,
            epochs=self.cfg.EPOCHS,
            validation_data=self.valid_gen,
            callbacks=cb1,
            class_weight=self.class_weights,
            verbose=1
        )

        p1_best = max(self.history_phase1.history['val_accuracy'])
        p1_ep   = len(self.history_phase1.history['accuracy'])
        print(f"\n  Phase 1 done: {p1_ep} epochs | best val_acc = {p1_best*100:.2f}%")

        # ── Phase 2 ───────────────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  PHASE 2 — {self.model_name.upper()} — Fine-Tuning")
        print(f"  Top layers unfrozen | LR={self.cfg.FINE_TUNE_LR}")
        print(f"{'='*60}\n")

        self.model_obj.prepare_fine_tuning()

        cb2 = get_callbacks(self.cfg, phase=2,
                            save_path=self._save_path,
                            model_name=self.model_name)

        self.history_phase2 = keras_model.fit(
            self.train_gen,
            epochs=self.cfg.FINE_TUNE_EPOCHS,
            validation_data=self.valid_gen,
            callbacks=cb2,
            class_weight=self.class_weights,
            verbose=1
        )

        p2_best = max(self.history_phase2.history['val_accuracy'])
        p2_ep   = len(self.history_phase2.history['accuracy'])
        print(f"\n  Phase 2 done: {p2_ep} epochs | best val_acc = {p2_best*100:.2f}%")

        combined = self._combine_histories()
        self._save_history(combined)

        best_overall = max(combined['val_accuracy'])
        print(f"\n[Trainer] {self.model_name.upper()} complete!")
        print(f"  Total epochs     : {p1_ep + p2_ep}")
        print(f"  Best val acc     : {best_overall*100:.2f}%")
        print(f"  Saved to         : {self._save_path}\n")

        return combined

    def _compute_class_weights(self) -> dict:
        classes = np.unique(self.train_gen.classes)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=self.train_gen.classes
        )
        weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
        print(f"\n[Trainer] Computed class weights ({self.model_name}):")
        for idx, w in weight_dict.items():
            inv_map = {v: k for k, v in self.train_gen.class_indices.items()}
            name = inv_map[idx]
            count = int(np.sum(self.train_gen.classes == idx))
            print(f"  [{idx}] {name:<32}: {count} imgs → {w:.4f}")
        return weight_dict

    def _combine_histories(self) -> dict:
        combined = {}
        for key in self.history_phase1.history:
            combined[key] = (self.history_phase1.history[key] +
                             self.history_phase2.history[key])
        combined['phase1_end'] = len(self.history_phase1.history['accuracy'])
        return combined

    def _save_history(self, combined: dict):
        path = os.path.join(self.cfg.LOGS_DIR,
                            f'history_{self.model_name}.csv')
        df = pd.DataFrame({k: v for k, v in combined.items()
                           if isinstance(v, list)})
        df.index.name = 'epoch'
        df.to_csv(path)
        print(f"[Trainer] History → {path}")
