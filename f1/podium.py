"""Inference from the frozen dense weights and full fitted preprocessing."""
import json
import math
from pathlib import Path
import numpy as np
from .features import FEATURES

GLOBAL = {"Grid position": .088, "Constructor past podium rate": .037,
          "Constructor points share": .024, "Driver past podium rate": .021,
          "Driver points share": .012, "Qualifying position": .011,
          "Circuit front-row conversion": .008, "Constructor lift at this circuit": .003,
          "Driver lift at this circuit": .003, "Q1 gap to fastest (%)": .001}


class Podium:
    def __init__(self, path=Path("artifacts/podium.json")):
        bundle = json.loads(Path(path).read_text())
        if bundle["features"] != list(FEATURES):
            raise ValueError("Feature order differs from the Milestone 1 model.")
        self.threshold = bundle["threshold"]
        self.limits = bundle["limits"]
        self.median, self.mean, self.scale, self.background = (
            np.array(bundle[k], dtype=float) for k in ["median", "mean", "scale", "background"])
        self.weights = [np.asarray(w, dtype=np.float32) for w in bundle["weights"]]

    def probabilities(self, rows):
        rows = np.array(rows, dtype=float, copy=True)
        rows[:, 0] = np.where(rows[:, 0] == 0, np.nan, rows[:, 0])
        x = ((np.where(np.isnan(rows), self.median, rows) - self.mean) / self.scale).astype("float32")
        w1, b1, w2, b2, w3, b3 = self.weights
        x = np.maximum(0, x @ w1 + b1)
        x = np.maximum(0, x @ w2 + b2)
        return (1 / (1 + np.exp(-np.clip(x @ w3 + b3, -80, 80)))).ravel()

    def validate(self, record):
        values = []
        for col, label in FEATURES.items():
            try:
                value = float(record[col])
            except (KeyError, ValueError, TypeError):
                raise ValueError(f"{label} requires a numeric value.") from None
            lo, hi = self.limits[col]
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{label} must be between {lo:g} and {hi:g}.")
            if col in ("grid", "qualifying_position") and not value.is_integer():
                raise ValueError(f"{label} must be a whole number.")
            values.append(value)
        return np.array([values])

    def explain(self, record):
        import shap
        row = self.validate(record)
        # MS1 cell 110. Probability-space output makes a .01 change one percentage point.
        explainer = shap.Explainer(self.probabilities, shap.maskers.Independent(self.background, max_samples=100),
                                   feature_names=list(FEATURES.values()), seed=42)
        result = explainer(row, silent=True)
        p = float(self.probabilities(row)[0])
        contributions = {label: round(100 * float(v), 4) for label, v in zip(FEATURES.values(), result.values[0])}
        baseline = float(result.base_values[0])
        if abs(baseline + sum(contributions.values()) / 100 - p) > .0001:
            raise ValueError("The local explanation does not reconstruct the prediction.")
        return {"probability": round(p, 6), "class": "Podium" if p >= self.threshold else "No podium",
                "threshold": self.threshold, "baseline": round(baseline, 6), "contributions_pp": contributions}
