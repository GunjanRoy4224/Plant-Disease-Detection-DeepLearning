
from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass
class Config:

    # =====================================================
    # PROJECT DIRECTORIES
    # =====================================================

    # Project root: CS663 Plant Disease Detection
    ROOT: Path = Path(__file__).resolve().parent.parent

    # Dataset directories
    DATA_DIR: Path = ROOT / "data"
    ORIGINAL_DATA_DIR: Path = DATA_DIR / "original"
    SPLITS_DIR: Path = DATA_DIR / "splits"

    # Output directories
    CHECKPOINT_DIR: Path = ROOT / "checkpoint"
    RESULTS_DIR: Path = ROOT / "result"

    # =====================================================
    # IMAGE CONFIGURATION
    # =====================================================

    IMAGE_SIZE: tuple = (256, 256)
    NUM_CLASSES: int = 38

    # =====================================================
    # TRAINING CONFIGURATION
    # =====================================================

    BATCH_SIZE: int = 64
    FALLBACK_BATCH_SIZE: int = 48

    NUM_WORKERS: int = 2
    PREFETCH_FACTOR: int = 2
    PIN_MEMORY: bool = True

    EPOCHS: int = 10
    MIN_EPOCHS: int = 5
    EARLY_STOPPING_PATIENCE: int = 0  # 0 disables early stopping so all epochs complete

    # =====================================================
    # OPTIMIZATION
    # =====================================================

    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4

    LR_PATIENCE: int = 2
    LR_FACTOR: float = 0.5

    AMP: bool = True
    USE_IMAGENET_PRETRAINED: bool = True

    # =====================================================
    # REPRODUCIBILITY
    # =====================================================

    SEED: int = 42

    # =====================================================
    # EXPERIMENT CONFIGURATION
    # =====================================================

    REPRESENTATIONS: tuple = (
        "color",
        "grayscale",
        "segmented"
    )

    MODELS: tuple = (
        "alexnet",
        "googlenet",
        "resnet18"
    )

    SPLIT_FILES: dict = field(default_factory=lambda: {
        "20_80": "Split_20_80_final.csv",
        "50_50": "Split_50_50_final.csv",
        "80_20": "Split_80_20_final.csv",
    })

    # =====================================================
    # CLASS MAPPING — 38 CLASSES
    # =====================================================

    CLASSES: list = field(default_factory=lambda: [
        "Apple___Apple_scab",
        "Apple___Black_rot",
        "Apple___Cedar_apple_rust",
        "Apple___healthy",
        "Blueberry___healthy",
        "Cherry_(including_sour)___Powdery_mildew",
        "Cherry_(including_sour)___healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy",
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape___healthy",
        "Orange___Haunglongbing_(Citrus_greening)",
        "Peach___Bacterial_spot",
        "Peach___healthy",
        "Pepper,_bell___Bacterial_spot",
        "Pepper,_bell___healthy",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Potato___healthy",
        "Raspberry___healthy",
        "Soybean___healthy",
        "Squash___Powdery_mildew",
        "Strawberry___Leaf_scorch",
        "Strawberry___healthy",
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus",
        "Tomato___healthy"
    ])

    @property
    def CLASS_TO_IDX(self):
        return {
            class_name: idx
            for idx, class_name in enumerate(self.CLASSES)
        }

    @property
    def DEVICE(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    # =====================================================
    # INITIALIZATION
    # =====================================================

    def prepare(self):

        self.CHECKPOINT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        if torch.cuda.is_available():

            torch.backends.cudnn.benchmark = True

            torch.backends.cuda.matmul.allow_tf32 = True

            torch.backends.cudnn.allow_tf32 = True

        return self


CFG = Config().prepare()