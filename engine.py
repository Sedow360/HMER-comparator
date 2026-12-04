"""
engine.py - loads each model's predictor class and runs it on cropped expressions.

Each models/<folder>/predict.py is expected to define a class whose name ends
with "Predictor" (e.g. BTTRPredictor) that:
  - takes no required constructor args (it loads its own checkpoint + vocab)
  - has .predict(pil_image) -> list[str]
"""

import importlib
import inspect

from PIL import Image

# Display name -> folder under models/
MODELS = {
    "Baseline": "baseline",
    "BTTR": "bttr",
}


def _find_predictor_class(module):
    """Return the class in the module whose name ends with 'Predictor'."""
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if name.endswith("Predictor") and obj.__module__ == module.__name__:
            return obj
    raise ImportError(f"No *Predictor class found in {module.__name__}")


class Engine:
    def __init__(self):
        self._cache = {}  # folder -> predictor instance or Exception

    def _load(self, folder: str):
        if folder not in self._cache:
            try:
                module = importlib.import_module(f"models.{folder}.predict")
                self._cache[folder] = _find_predictor_class(module)()
            except Exception as e:  # keep the demo alive if one model breaks
                self._cache[folder] = e
        return self._cache[folder]

    def predict_one(self, folder: str, crop: Image.Image) -> str:
        predictor = self._load(folder)
        if isinstance(predictor, Exception):
            return f"[load error] {predictor}"
        try:
            result = predictor.predict(crop)
            return result[0] if isinstance(result, (list, tuple)) else str(result)
        except Exception as e:
            return f"[predict error] {e}"

    def predict_all(self, crop: Image.Image) -> dict:
        return {name: self.predict_one(folder, crop) for name, folder in MODELS.items()}


ENGINE = Engine()