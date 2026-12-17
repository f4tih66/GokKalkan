"""Makine öğrenmesi: fizik özellikleri üzerinde, her saldırı türü için bir gradient boosting modeli."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .fizik import KANALLAR
from .ozellik import ADLAR, kanal_hedefi, ozellikler
from .saldiri import rastgele, uygula
from .ucus import Ucus


class GradyanArtirma:
    ad = "ML (LightGBM)"

    def __init__(self, kopya: int = 4, tohum: int = 0):
        self.kopya, self.tohum = kopya, tohum  # kopya: tür başına saldırılı kopya sayısı

    def fit(self, normal: list[Ucus]) -> GradyanArtirma:
        rng = np.random.default_rng(self.tohum)
        self.agaclar = []
        for j, tur in enumerate(KANALLAR):
            x, y, w = [], [], []
            for u in normal:
                ornekler = [(u, None)] + [(uygula(u, rastgele(u, rng, tur)), tur) for _ in range(self.kopya)]
                for v, t in ornekler:
                    e, a = (d[:, j] for d in kanal_hedefi(v, t))
                    sec = np.flatnonzero(a > 0)[rng.integers(0, 3) :: 3]  # komşu adımlar neredeyse aynı
                    x.append(ozellikler(v)[sec])
                    y.append(e[sec])
                    w.append(np.full(len(sec), float(self.kopya) if t is None else 1.0))
            model = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=400,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_lambda=5.0,
                random_state=self.tohum,
                n_jobs=8,
                verbose=-1,
            )
            model.fit(np.vstack(x), np.concatenate(y), sample_weight=np.concatenate(w), feature_name=ADLAR)
            self.agaclar.append(model.booster_)
        return self

    def skor(self, u: Ucus) -> np.ndarray:
        return self._tahmin(ozellikler(u))

    def son_skor(self, u: Ucus) -> np.ndarray:
        """Yalnızca son adımın skoru, (1, 2)."""
        return self._tahmin(ozellikler(u)[-1:])

    def _tahmin(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([a.predict(x, raw_score=True, num_threads=4) for a in self.agaclar])
