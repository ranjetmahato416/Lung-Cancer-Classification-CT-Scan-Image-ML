"""
config/config.py
────────────────────────────────────────────────────────────────
Central configuration. Updated to support ResNet50, DenseNet121, InceptionV3.

KEY CHANGE: IMG_SIZE is now per-model.
    ResNet50    requires 224×224
    DenseNet121 requires 224×224
    InceptionV3 requires 299×299  ← different!
"""
import os


class Config:
    SEED: int = 42

    # Default image size (ResNet50 + DenseNet121)
    # InceptionV3 overrides this to 299 inside its model class
    IMG_SIZE: int = 224
    IMG_SHAPE: tuple = (224, 224, 3)

    # Per-model image sizes
    IMG_SIZES: dict = {
        'resnet50'   : 224,
        'densenet121': 224,
        # 'inceptionv3': 299,   # InceptionV3 needs 299×299 minimum
        'efficientnet': 224,
    }

    BATCH_SIZE: int = 16
    EPOCHS: int = 50
    FINE_TUNE_EPOCHS: int = 30
    LEARNING_RATE: float = 1e-4
    FINE_TUNE_LR: float = 1e-5
    MODEL_NAME = 'resnet50'

    # Per-model fine-tune layer counts
    # (how many layers from the end to unfreeze in Phase 2)
    FINE_TUNE_LAYERS: dict = {
        'resnet50'   : 100,   # ResNet50 has 175 layers, unfreeze last 30
        'densenet121': 30,   # DenseNet121 has 427 layers, unfreeze last 30
        # 'inceptionv3': 30,   # InceptionV3 has 311 layers, unfreeze last 30
        'efficientnet': 150,   # EfficientNetB0 has ~237 layers, freeze first 150
    }

    # Get the value for current model
    FINE_TUNE_FROM = FINE_TUNE_LAYERS.get(MODEL_NAME, 100)

    USE_CLASS_WEIGHTS: bool = True

    DENSE_UNITS_1: int = 256
    DENSE_UNITS_2: int = 128
    DROPOUT_RATE_1: float = 0.5
    DROPOUT_RATE_2: float = 0.3

    EARLY_STOP_PATIENCE: int = 8
    REDUCE_LR_PATIENCE: int = 4
    REDUCE_LR_FACTOR: float = 0.5

    CLASS_NAMES: list = [
        'adenocarcinoma',
        'large.cell.carcinoma',
        'normal',
        'squamous.cell.carcinoma'
    ]
    NUM_CLASSES: int = 4

    DISPLAY_NAMES: list = [
        'Adenocarcinoma',
        'Large Cell Carcinoma',
        'Normal',
        'Squamous Cell Carcinoma'
    ]

    # ── File Paths ───────────────────────────────────────────────────────────
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DATA_DIR: str   = os.path.join(BASE_DIR, 'data', 'raw')
    TRAIN_DIR: str  = os.path.join(DATA_DIR, 'train')
    VALID_DIR: str  = os.path.join(DATA_DIR, 'valid')
    TEST_DIR: str   = os.path.join(DATA_DIR, 'test')

    OUTPUT_DIR: str      = os.path.join(BASE_DIR, 'outputs')
    PLOTS_DIR: str       = os.path.join(OUTPUT_DIR, 'plots')
    LOGS_DIR: str        = os.path.join(OUTPUT_DIR, 'logs')
    CHECKPOINTS_DIR: str = os.path.join(OUTPUT_DIR, 'checkpoints')

    # Per-model checkpoint paths — each model saves separately
    RESNET50_SAVE_PATH:    str = os.path.join(CHECKPOINTS_DIR, 'best_resnet50.keras')
    DENSENET_SAVE_PATH:    str = os.path.join(CHECKPOINTS_DIR, 'best_densenet121.keras')
    # INCEPTIONV3_SAVE_PATH: str = os.path.join(CHECKPOINTS_DIR, 'best_inceptionv3.keras')
    EFFICIENTNET_SAVE_PATH: str = os.path.join(CHECKPOINTS_DIR, 'best_efficientnet.keras')  

    # Generic fallback (used by old evaluate.py)
    MODEL_SAVE_PATH: str  = os.path.join(CHECKPOINTS_DIR, 'best_model.keras')
    HISTORY_CSV_PATH: str = os.path.join(LOGS_DIR, 'training_history.csv')

    def __init__(self):
        os.makedirs(self.PLOTS_DIR,       exist_ok=True)
        os.makedirs(self.LOGS_DIR,        exist_ok=True)
        os.makedirs(self.CHECKPOINTS_DIR, exist_ok=True)

    def get_img_size(self, model_name: str) -> int:
        """Return the correct image size for a given model."""
        return self.IMG_SIZES.get(model_name.lower(), self.IMG_SIZE)

    def get_save_path(self, model_name: str) -> str:
        """Return the checkpoint save path for a given model."""
        paths = {
            'resnet50'   : self.RESNET50_SAVE_PATH,
            'densenet121': self.DENSENET_SAVE_PATH,
            'efficientnet': self.EFFICIENTNET_SAVE_PATH,
        }
        return paths.get(model_name.lower(),
                         os.path.join(self.CHECKPOINTS_DIR,
                                      f'best_{model_name.lower()}.keras'))

    def __repr__(self) -> str:
        return (
            f"\n{'='*55}\n  PROJECT CONFIGURATION\n{'='*55}\n"
            f"  Batch size       : {self.BATCH_SIZE}\n"
            f"  Max epochs P1    : {self.EPOCHS}\n"
            f"  Max epochs P2    : {self.FINE_TUNE_EPOCHS}\n"
            f"  Learning rate P1 : {self.LEARNING_RATE}\n"
            f"  Learning rate P2 : {self.FINE_TUNE_LR}\n"
            f"  Use class weights: {self.USE_CLASS_WEIGHTS}\n"
            f"  Num classes      : {self.NUM_CLASSES}\n"
            f"  Classes          : {self.CLASS_NAMES}\n"
            f"  Train dir        : {self.TRAIN_DIR}\n"
            f"{'='*55}\n"
        )
