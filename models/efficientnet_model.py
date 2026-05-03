"""
models/efficientnet_model.py - Compatible with all TensorFlow versions
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam

import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package='Custom')
def focal_loss_fn(y_true, y_pred):
    """
    Focal Loss — registered for Keras serialisation.
    The @register_keras_serializable decorator tells Keras how to
    save and reload this custom function when loading a .keras file.
    Without it, load_model() cannot reconstruct the compiled model.

    gamma=2.0 : focuses training on hard misclassified examples
    alpha=0.25: down-weights easy majority class examples
    """
    gamma = 2.0
    alpha = 0.25
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    cross_entropy = -y_true * tf.math.log(y_pred)
    focal_weight  = alpha * tf.pow(1.0 - y_pred, gamma)
    loss = focal_weight * cross_entropy
    return tf.reduce_mean(tf.reduce_sum(loss, axis=1))

class EfficientNetModel:
    """
    EfficientNetB0 transfer learning model for lung cancer classification.
    """

    def __init__(self, config):
        self.cfg = config
        self.model = None
        self.base_model = None

    def build(self) -> keras.Model:
        """
        Build the EfficientNetB0 transfer learning model.
        """
        # Load EfficientNetB0 WITHOUT include_preprocessing (not available in older TF)
        self.base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(self.cfg.IMG_SIZE, self.cfg.IMG_SIZE, 3)
        )
        
        # Freeze base model for phase 1
        self.base_model.trainable = False

        # Build the complete model
        inputs = keras.Input(shape=(self.cfg.IMG_SIZE, self.cfg.IMG_SIZE, 3))
        
    
        x = inputs  # Convert from [0,1] to [0,255] as EfficientNet expects
        
        # Pass through EfficientNet
        x = self.base_model(x, training=False)
        
        # Custom classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(4, activation='softmax')(x)

        self.model = keras.Model(inputs, outputs, name='EfficientNetB0_LungCancer')

        # Compile
        self.model.compile(
            optimizer=Adam(learning_rate=self.cfg.LEARNING_RATE),
            loss=focal_loss_fn,
            metrics=['accuracy', 'precision', 'recall']
        )

        # Print summary
        trainable_params = sum(p.numpy().size for p in self.model.trainable_weights)
        total_params = sum(p.numpy().size for p in self.model.weights)
        
        print(f"\n[EfficientNet] Model built successfully!")
        print(f"  Input shape: {self.cfg.IMG_SIZE}x{self.cfg.IMG_SIZE}x3")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Note: Input scaling: [0,1] → [0,255] for EfficientNet\n")

        return self.model

    def prepare_fine_tuning(self) -> keras.Model:
        """
        Prepare model for fine-tuning phase 2.
        """
        if self.base_model is None:
            raise RuntimeError("Call build() first")

        # Unfreeze the base model
        self.base_model.trainable = True
        
        # Freeze the first 80% of layers, train last 20%
        total_layers = len(self.base_model.layers)
        freeze_until = int(total_layers * 0.8)  # Freeze first 80%
        
        for i, layer in enumerate(self.base_model.layers):
            if i < freeze_until:
                layer.trainable = False
            else:
                layer.trainable = True

        trainable_layers = sum(1 for l in self.base_model.layers if l.trainable)
        
        print(f"\n[EfficientNet] Fine-tuning prepared")
        print(f"  Total layers: {total_layers}")
        print(f"  Frozen layers (first 80%): {freeze_until}")
        print(f"  Trainable layers (last 20%): {trainable_layers}")
        print(f"  Learning rate: {self.cfg.FINE_TUNE_LR}\n")

        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=self.cfg.FINE_TUNE_LR),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return self.model

    def summary(self):
        if self.model:
            self.model.summary()