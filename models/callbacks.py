"""
models/callbacks.py — Updated to accept dynamic save_path and model_name.
"""
import os
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)


def get_callbacks(config, phase: int = 1,
                  save_path: str = None,
                  model_name: str = 'model') -> list:
    """
    Build training callbacks.

    Args:
        config    : Config instance.
        phase     : 1 = feature extraction, 2 = fine-tuning.
        save_path : Where to save best model checkpoint.
                    Defaults to config.MODEL_SAVE_PATH if not provided.
        model_name: Used for CSV log filename.

    Returns:
        List of Keras Callback objects.
    """
    if save_path is None:
        save_path = config.MODEL_SAVE_PATH

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=config.EARLY_STOP_PATIENCE,
        restore_best_weights=True,
        verbose=1
    )

    checkpoint = ModelCheckpoint(
        filepath=save_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=config.REDUCE_LR_FACTOR,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=1e-7 if phase == 1 else 1e-8,
        verbose=1
    )

    log_filename = f'training_{model_name}_phase{phase}.csv'
    csv_logger = CSVLogger(
        filename=os.path.join(config.LOGS_DIR, log_filename),
        append=False
    )

    print(f"\n[Callbacks] {model_name.upper()} Phase {phase} callbacks:")
    print(f"  EarlyStopping     : patience={config.EARLY_STOP_PATIENCE}, monitor=val_loss")
    print(f"  ModelCheckpoint   : saves to {save_path}")
    print(f"  ReduceLROnPlateau : patience={config.REDUCE_LR_PATIENCE}, "
          f"factor={config.REDUCE_LR_FACTOR}")
    print(f"  CSVLogger         : {log_filename}\n")

    return [early_stopping, checkpoint, reduce_lr, csv_logger]
