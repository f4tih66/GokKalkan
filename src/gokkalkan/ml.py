"""Makine öğrenmesi: fizik özellikleri üzerinde gradient boosting."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .ozellik import ADLAR, hedef, ozellikler
from .saldiri import rastgele, uygula
from .ucus import Ucus


class GradyanArtirma:
    ad = "ML (LightGBM)"

    def __init__(self, kopya: int = 6, tohum: int = 0):
        self.kopya, self.tohum = kopya, tohum

    def fit(self, normal: list[Ucus]) -> GradyanArtirma:
        rng = np.random.default_rng(self.tohum)
        x, y, w = [], [], []
        for u in normal:
            for v in [u, *(uygula(u, rastgele(u, rng)) for _ in range(self.kopya))]:
                e, a = hedef(v)
                sec = np.flatnonzero(a > 0)[rng.integers(0, 3) :: 3]  # komşu adımlar neredeyse aynı
                x.append(ozellikler(v)[sec])
                y.append(e[sec])
                w.append(np.full(len(sec), float(self.kopya) if v is u else 1.0))
        y = np.concatenate(y)
        self.booster = (
            lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=400,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                random_state=self.tohum,
                n_jobs=8,
                verbose=-1,
            )
            .fit(np.vstack(x), y, sample_weight=np.concatenate(w), feature_name=ADLAR)
            .booster_
        )
        return self

    def skor(self, u: Ucus) -> np.ndarray:
        return self.booster.predict(ozellikler(u), raw_score=True)
