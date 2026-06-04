"""
classifier.py
-------------
Loads the saved model artifacts from the notebook and exposes a single
predict() method that replicates the notebook's predict_app_type() pipeline:

    raw feature dict
        → sentinel flag columns
        → replace -1 with 0
        → RobustScaler
        → XGBoost
        → class name + confidence + all probabilities
"""

import math
import os
import sys
from typing import Dict, List

import numpy as np

from config import MODEL_DIR, MODEL_FILES, HISTORY_REVAL_PACKETS


# ══════════════════════════════════════════════════════════════════════════
#  TrafficClassifier
# ══════════════════════════════════════════════════════════════════════════

class TrafficClassifier:
    """
    Wraps all model artifacts and provides a clean predict() interface.

    Usage
    -----
        clf = TrafficClassifier()           # loads from MODEL_DIR in config.py
        result = clf.predict(feature_dict)  # dict with 23 ISCX feature names
        print(result["predicted_class"], result["confidence"])
    """

    def __init__(self, model_dir: str = MODEL_DIR) -> None:
        try:
            import joblib
        except ImportError:
            raise RuntimeError("joblib not installed. Run: pip install joblib")

        self._model_dir = model_dir
        self.model          = self._load("model")
        self.scaler         = self._load("scaler")
        self.le             = self._load("label_encoder")
        self.all_features:  List[str] = self._load("feature_cols")
        self.sentinel_cols: List[str] = self._load("sentinel_cols")

        # Pre-compute which positions in all_features are sentinel-flagged
        self._numeric_cols = [c for c in self.all_features if not c.startswith("flag_")]
        self._flag_cols    = [c for c in self.all_features if c.startswith("flag_")]

        print(f"✅  Model loaded successfully")
        print(f"    Classes  : {list(self.le.classes_)}")
        print(f"    Features : {len(self.all_features)}  "
              f"({len(self.sentinel_cols)} sentinel columns, "
              f"{len(self._flag_cols)} flag columns)")

    # ------------------------------------------------------------------
    def _load(self, key: str):
        import joblib
        fname = MODEL_FILES[key]
        path  = os.path.join(self._model_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                f"Copy all .pkl files to: {os.path.abspath(self._model_dir)}"
            )
        return joblib.load(path)

    # ------------------------------------------------------------------
    def predict(self, raw_features: dict, n_packets: int = 0, history: list = None) -> Dict:
        """
        Classify one network flow.

        Parameters
        ----------
        raw_features : dict
            Keys are the 23 ISCX feature column names.
            Missing keys default to 0.

        Returns
        -------
        dict with:
            "predicted_class"    str    e.g. "VoIP"
            "confidence"         float  probability of the predicted class
            "all_probabilities"  dict   {class_name: probability}
        """

        # ── Step 1: resolve numeric values ─────────────────────────────
        proc: Dict[str, float] = {}
        flags: Dict[str, float] = {}

        for col in self._numeric_cols:
            val = float(raw_features.get(col, 0.0))

            if col in self.sentinel_cols:
                # Create the binary flag (1 if the raw value was -1)
                flag_name      = f"flag_{col}"
                flags[flag_name] = 1.0 if val == -1.0 else 0.0
                # Replace sentinel with 0 for the actual feature
                val = 0.0 if val == -1.0 else val

            proc[col] = val

        # ── Step 2: build the full feature vector in ALL_FEATURES order ─
        vec: List[float] = []
        for col in self.all_features:
            if col.startswith("flag_"):
                vec.append(flags.get(col, 0.0))
            else:
                vec.append(proc.get(col, 0.0))

        # ── Step 3: guard against NaN / Inf ────────────────────────────
        vec = [0.0 if (math.isnan(v) or math.isinf(v)) else v for v in vec]

        # ── Step 4: scale ───────────────────────────────────────────────
        arr    = np.array(vec, dtype=np.float64).reshape(1, -1)
        arr_sc = self.scaler.transform(arr)

        # ── Step 5: predict ─────────────────────────────────────────────
        pred_enc = int(self.model.predict(arr_sc)[0])
        probas   = self.model.predict_proba(arr_sc)[0]

        predicted_class = self.le.inverse_transform([pred_enc])[0]
        confidence      = float(probas[pred_enc])

        # ── Step 6: Overrides ───────────────────────────────────────────
        if predicted_class == "Browsing" and n_packets >= HISTORY_REVAL_PACKETS:
            if history and "Browsing" in history:
                predicted_class = "Streaming"
                confidence = 0.85  # Dynamic forced confidence

        all_probs       = {
            cls: float(p)
            for cls, p in zip(self.le.classes_, probas)
        }

        return {
            "predicted_class"   : predicted_class,
            "confidence"        : confidence,
            "all_probabilities" : all_probs,
        }
