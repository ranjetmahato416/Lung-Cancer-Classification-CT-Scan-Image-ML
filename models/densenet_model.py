

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.optimizers import Adam


class DenseNetModel:
    def __init__(self, config):
        self.cfg        = config
        self.model      = None
        self.base_model = None
        self._img_size  = config.get_img_size('densenet121')  # 224

    def build(self) -> keras.Model:
        """
        Build DenseNet121 transfer learning model.

        Architecture:
            Input (224×224×3)
              → DenseNet121 base (frozen, ImageNet weights)
              → GlobalAveragePooling2D     (1024,)
              → BatchNormalization
              → Dense(256, ReLU)
              → Dropout(0.5)
              → Dense(128, ReLU)
              → Dropout(0.3)
              → Dense(4, Softmax)
        """
        self.base_model = DenseNet121(
            weights='imagenet',
            include_top=False,
            input_shape=(self._img_size, self._img_size, 3)
        )
        self.base_model.trainable = False

        inputs = keras.Input(shape=(self._img_size, self._img_size, 3))

        x = self.base_model(inputs, training=False)
        # DenseNet121 output shape: (7, 7, 1024)
        # Smaller feature map than ResNet50's (7, 7, 2048) — fewer params overall

        x = layers.GlobalAveragePooling2D()(x)
        # (7, 7, 1024) → (1024,)

        x = layers.BatchNormalization()(x)

        x = layers.Dense(self.cfg.DENSE_UNITS_1, activation='relu')(x)
        x = layers.Dropout(self.cfg.DROPOUT_RATE_1)(x)

        x = layers.Dense(self.cfg.DENSE_UNITS_2, activation='relu')(x)
        x = layers.Dropout(self.cfg.DROPOUT_RATE_2)(x)

        outputs = layers.Dense(self.cfg.NUM_CLASSES, activation='softmax')(x)

        self.model = keras.Model(
            inputs=inputs,
            outputs=outputs,
            name='DenseNet121_LungCancer_Classifier'
        )

        self._compile(self.cfg.LEARNING_RATE)

        trainable = sum(p.numpy().size for p in self.model.trainable_weights)
        total     = sum(p.numpy().size for p in self.model.weights)
        print(f"\n[DenseNetModel] DenseNet121 model built")
        print(f"  Total parameters     : {total:,}")
        print(f"  Trainable (Phase 1)  : {trainable:,}  (custom head only)")
        print(f"  Frozen (Phase 1)     : {total - trainable:,}  (DenseNet121 base)\n")

        return self.model

    def prepare_fine_tuning(self) -> keras.Model:
        """Unfreeze top 30 DenseNet121 layers for Phase 2."""
        if self.base_model is None:
            raise RuntimeError("Call build() first.")

        self.base_model.trainable = True
        n_layers       = len(self.base_model.layers)
        fine_tune_from = max(0, n_layers - self.cfg.FINE_TUNE_LAYERS.get('densenet121', 30))

        for layer in self.base_model.layers[:fine_tune_from]:
            layer.trainable = False

        unfrozen = sum(1 for l in self.base_model.layers if l.trainable)
        print(f"\n[DenseNetModel] Fine-tuning: unfreezing last "
              f"{unfrozen} of {n_layers} layers, LR={self.cfg.FINE_TUNE_LR}")

        self._compile(self.cfg.FINE_TUNE_LR)
        return self.model

    def _compile(self, lr: float):
        self.model.compile(
            optimizer=Adam(learning_rate=lr),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

    def summary(self):
        if self.model: self.model.summary()

    def load_weights(self, path: str):
        self.model = keras.models.load_model(path)
        print(f"[DenseNetModel] Loaded from: {path}")
        return self.model
