"""
Landmodellen die verbeter_europa.py traint en demo_europa.py gebruikt.
(In een apart bestand, zodat een opgeslagen model later weer geladen kan worden.)
"""

import numpy as np
from scipy.special import erf


class MLPLand:
    """Klein neuraal netwerk: vingerafdruk -> verborgen laag (GELU) -> kans per land.
    Na het trainen (met PyTorch) worden de gewichten als numpy-arrays bewaard."""

    def __init__(self, W1, b1, W2, b2, classes):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2
        self.classes_ = np.asarray(classes)

    def predict_proba(self, Z):
        h = Z @ self.W1 + self.b1
        h = 0.5 * h * (1 + erf(h / np.sqrt(2)))          # GELU
        L = h @ self.W2 + self.b2
        L = L - L.max(1, keepdims=True)
        P = np.exp(L)
        return P / P.sum(1, keepdims=True)


class Ensemble:
    """Gemiddelde van de kansen van meerdere modellen (met gewichten)."""

    def __init__(self, modellen, gewichten, classes):
        self.modellen, self.gewichten = modellen, np.asarray(gewichten, float)
        self.classes_ = np.asarray(classes)

    def predict_proba(self, Z):
        P = np.zeros((len(Z), len(self.classes_)))
        for m, g in zip(self.modellen, self.gewichten):
            kol = [list(self.classes_).index(c) for c in m.classes_]
            P[:, kol] += g * m.predict_proba(Z)
        return P / self.gewichten.sum()
