import joblib
import numpy as np
from pathlib import Path

MODELS_DIR = Path("models")

class ModelLoader:
    """
    Singleton-style loader — model loaded once at startup,
    reused for every prediction request.
    """
    def __init__(self):
        self.model        = None
        self.scaler       = None
        self.feature_names = None
        self.model_type   = None
        self._loaded      = False

    def load(self):
        if self._loaded:
            return  # already loaded, skip

        print("⏳ Loading model artifacts...")

        self.model = joblib.load(MODELS_DIR / "best_model.pkl")
        self.scaler = joblib.load(MODELS_DIR / "scaler.pkl")
        self.feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
        self.model_type = type(self.model).__name__
        self._loaded = True

        print(f"✅ Loaded: {self.model_type}")
        print(f"   Features: {len(self.feature_names)}")

    def is_ready(self) -> bool:
        return self._loaded


# Global singleton instance
loader = ModelLoader()