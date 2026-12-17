"""ML ve DL skorlarını birleştirir: her skor normal uçuştaki dağılımına göre ölçeklenip ortalanır."""

from __future__ import annotations

import numpy as np


class Hibrit:
    ad = "Hibrit (ML + DL)"

    def fit(self, ml: list[np.ndarray], dl: list[np.ndarray]) -> Hibrit:
        self.ayar_ = []
        for skorlar in (ml, dl):
            s = np.concatenate(skorlar)
            orta, ust = np.percentile(s, [50, 99])
            self.ayar_.append((orta, max(ust - orta, 1e-6)))
        return self

    def birlestir(self, ml: np.ndarray, dl: np.ndarray) -> np.ndarray:
        (m0, m1), (d0, d1) = self.ayar_
        return 0.5 * ((ml - m0) / m1 + (dl - d0) / d1)
