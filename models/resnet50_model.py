

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam


class LungCancerModel:
    """
    Builds and manages the ResNet50 transfer learning model
    for lung cancer type classification.
    """

    def __init__(self, config):
        """
        Args:
            config: Config instance with hyperparameters and settings.
        """
        self.cfg = config
        self.model = None        # Will hold the compiled Keras model
        self.base_model = None   # Will hold the ResNet50 base separately
                                 # (needed to freeze/unfreeze in Phase 2)

    # ── Build ────────────────────────────────────────────────────────────────

    def build(self) -> keras.Model:
        """
        Construct the full model and compile it for Phase 1 training.

        Architecture:
            Input (224×224×3)
              → ResNet50 base (frozen, ImageNet weights)
              → GlobalAveragePooling2D       reduces (7,7,2048) → (2048,)
              → BatchNormalization           stabilises activations
              → Dense(256, ReLU)             learns combinations of features
              → Dropout(0.4)                 prevents overfitting
              → Dense(128, ReLU)             second classification layer
              → Dropout(0.3)
              → Dense(4, Softmax)            outputs 4 class probabilities

        Returns:
            Compiled keras.Model ready for Phase 1 training.
        """

        # ── Load pre-trained ResNet50 base ───────────────────────────────────
        self.base_model = ResNet50(
            weights='imagenet',
            # Load weights trained on ImageNet (1.2M images, 1000 classes).
            # This is the core of transfer learning — we start with a model
            # that already understands edges, textures, shapes and objects.

            include_top=False,
            # Exclude the original 1000-class output layer.
            # We replace it with our own 4-class head below.

            input_shape=self.cfg.IMG_SHAPE
            # Tell ResNet50 to expect 224×224 RGB images.
            # Must match what our ImageDataGenerator produces.
        )

        # ── Freeze all base model layers for Phase 1 ─────────────────────────
        self.base_model.trainable = False
        # trainable=False means: do not compute gradients for these layers.
        # Their weights stay exactly as downloaded from ImageNet training.
        # This is fast to train because only our small head has free parameters.

        # ── Define the model using Functional API ─────────────────────────────
        # Functional API (vs Sequential): allows more complex architectures,
        # multiple inputs/outputs, and layer reuse — better for research work.

        inputs = keras.Input(shape=self.cfg.IMG_SHAPE)
        # Defines the entry point of the model.
        # Shape = (224, 224, 3) — one image at a time (batch dimension is implicit).

        x = self.base_model(inputs, training=False)
        # Pass input through frozen ResNet50.
        # training=False is CRITICAL: tells BatchNormalization layers inside ResNet50
        # to use their stored running statistics, not the current batch's statistics.
        # If you forget this, fine-tuning performance will be unexpectedly poor.
        # Output shape: (7, 7, 2048) — a 7×7 grid of 2048 feature maps.

        x = layers.GlobalAveragePooling2D()(x)
        # Compute the spatial average of each feature map.
        # (7, 7, 2048) → (2048,)
        # Alternative: Flatten() would give (7×7×2048,) = (100352,) — much larger,
        # more parameters, more prone to overfitting.
        # GlobalAveragePooling summarises WHERE features appear — better for classification.

        x = layers.BatchNormalization()(x)
        # Normalise the 2048-dimensional vector: subtract mean, divide by std.
        # Keeps values in a healthy range, speeds up convergence, mild regularisation.

        x = layers.Dense(self.cfg.DENSE_UNITS_1, activation='relu')(x)
        # Fully connected layer: 2048 inputs → 256 outputs.
        # Each output neuron learns a weighted combination of the 2048 features.
        # ReLU (Rectified Linear Unit): f(x) = max(0, x)
        # Sets all negative values to 0, adding non-linearity.
        # Without activation functions, stacking Dense layers is equivalent to one layer.

        x = layers.Dropout(self.cfg.DROPOUT_RATE_1)(x)
        # During training: randomly zero out 40% of the 256 neurons per forward pass.
        # This forces the network to learn redundant representations — no single
        # neuron can be relied upon. Strong regularisation against overfitting.
        # During inference (predict): dropout is automatically DISABLED — all neurons active.

        x = layers.Dense(self.cfg.DENSE_UNITS_2, activation='relu')(x)
        # Second dense layer: 256 inputs → 128 outputs.
        # Provides another level of abstraction before the final classification.

        x = layers.Dropout(self.cfg.DROPOUT_RATE_2)(x)
        # Lighter dropout on second layer (30%) — already regularised by earlier dropout.

        outputs = layers.Dense(self.cfg.NUM_CLASSES, activation='softmax')(x)
        # Final classification layer: 128 inputs → 4 outputs (one per class).
        # Softmax converts raw scores to probabilities that sum to exactly 1.0.
        # e.g. [0.72, 0.08, 0.15, 0.05]
        #       adeno  large  norm  squa   → predicted class: adenocarcinoma (72% confidence)

        # ── Assemble the model ────────────────────────────────────────────────
        self.model = keras.Model(
            inputs=inputs,
            outputs=outputs,
            name='ResNet50_LungCancer_Classifier'
        )

        # ── Compile for Phase 1 ───────────────────────────────────────────────
        self._compile(learning_rate=self.cfg.LEARNING_RATE)

        # Print summary
        trainable_params = sum(
            p.numpy().size for p in self.model.trainable_weights
        )
        total_params = sum(
            p.numpy().size for p in self.model.weights
        )
        print(f"\n[Model] ResNet50 transfer learning model built")
        print(f"  Total parameters     : {total_params:,}")
        print(f"  Trainable (Phase 1)  : {trainable_params:,}  "
              f"(only custom head)")
        print(f"  Frozen (Phase 1)     : {total_params - trainable_params:,}  "
              f"(ResNet50 base)\n")

        return self.model

    # ── Fine-Tuning ──────────────────────────────────────────────────────────

    def prepare_fine_tuning(self) -> keras.Model:
        """
        Unfreeze the top layers of ResNet50 and recompile for Phase 2.

        Call this AFTER Phase 1 training is complete.

        Strategy:
            - Unfreeze layers from index FINE_TUNE_FROM onwards
            - Keep earlier layers frozen (they learn universal low-level features)
            - Recompile with learning rate 10× smaller than Phase 1

        Returns:
            Recompiled keras.Model ready for Phase 2 fine-tuning.
        """
        if self.base_model is None:
            raise RuntimeError("Call build() before prepare_fine_tuning()")

        # Make all base layers trainable first
        self.base_model.trainable = True

        # Then re-freeze everything before FINE_TUNE_FROM
        for layer in self.base_model.layers[:self.cfg.FINE_TUNE_FROM]:
            layer.trainable = False
        # Layers from FINE_TUNE_FROM onwards remain trainable

        # Count how many layers are now unfrozen
        unfrozen = sum(
            1 for layer in self.base_model.layers if layer.trainable
        )
        print(f"\n[Model] Fine-tuning prepared")
        print(f"  Unfreezing layers from index : {self.cfg.FINE_TUNE_FROM}")
        print(f"  Unfrozen ResNet50 layers     : {unfrozen}")
        print(f"  Fine-tune learning rate      : {self.cfg.FINE_TUNE_LR}\n")

        # Recompile with smaller learning rate
        self._compile(learning_rate=self.cfg.FINE_TUNE_LR)

        return self.model

    # ── Compile Helper ───────────────────────────────────────────────────────

    def _compile(self, learning_rate: float):
        """
        Compile the model with Adam optimiser and categorical cross-entropy loss.

        Args:
            learning_rate: Learning rate for the Adam optimiser.
        """
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            # Adam (Adaptive Moment Estimation):
            # Maintains per-parameter learning rates that adapt during training.
            # Better than plain SGD for most deep learning tasks.

            loss='categorical_crossentropy',
            # Measures the difference between predicted probabilities and true labels.
            # Penalises confident wrong predictions heavily — good for classification.
            # 'categorical' because our labels are one-hot encoded vectors.

            metrics=['accuracy']
            # Track and report classification accuracy each epoch.
        )

    # ── Utilities ────────────────────────────────────────────────────────────

    def summary(self):
        """Print the full Keras model summary."""
        if self.model is None:
            raise RuntimeError("Call build() first.")
        self.model.summary()

    def load_weights(self, path: str):
        """
        Load saved weights from a checkpoint file.

        Args:
            path: Path to the .keras model file.
        """
        self.model = keras.models.load_model(path)
        print(f"[Model] Weights loaded from: {path}")
        return self.model
