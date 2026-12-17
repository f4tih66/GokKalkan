"""Kanal skorlarını ortak ölçeğe getirir ve tek alarm skoruna indirir.

İki saldırı türünün izi farklı büyüklüktedir. Tek eşik, belirgin izin eşiğini zayıf ize de dayatır.
Bu yüzden her kanal kendi yanlış alarm bütçesiyle ölçeklenir: 0 olağan uçuş, 1 kanalın kendi eşiği.
"""

from __future__ import annotations

import numpy as np

from .degerlendir import HEDEF_YANLIS_ALARM, esik_sec


class Kalibre:
    def fit(self, normal: list[np.ndarray]) -> Kalibre:
        orta = np.median(np.concatenate(normal), axis=0)
        ust = [esik_sec([s[:, j] for s in normal], HEDEF_YANLIS_ALARM / 2) for j in range(len(orta))]
        self.orta, self.genislik = orta, np.maximum(np.array(ust) - orta, 1e-6)
        return self

    def __call__(self, skor: np.ndarray) -> np.ndarray:
        return (skor - self.orta) / self.genislik

    def sozluk(self) -> dict:
        return {"orta": self.orta.tolist(), "genislik": self.genislik.tolist()}

    @classmethod
    def sozlukten(cls, d: dict) -> Kalibre:
        k = cls()
        k.orta, k.genislik = np.array(d["orta"]), np.array(d["genislik"])
        return k


class KararKatmani:
    """Model skorları (n, 2) -> ölçekli kanal skorları. Hibrit, ML ve DL'nin ölçekli ortalamasıdır."""

    def fit(self, ham: dict[str, list[np.ndarray]]) -> KararKatmani:
        self.kal = {m: Kalibre().fit(s) for m, s in ham.items()}
        ort = [self._ortalama(a, b) for a, b in zip(ham["ml"], ham["dl"], strict=True)]
        self.kal["hibrit"] = Kalibre().fit(ort)
        self.esik = {}
        for m in self.kal:
            kaynak = ort if m == "hibrit" else ham[m]
            self.esik[m] = esik_sec([self.kal[m](s).max(axis=1) for s in kaynak])
        return self

    def _ortalama(self, ml: np.ndarray, dl: np.ndarray) -> np.ndarray:
        return 0.5 * (self.kal["ml"](ml) + self.kal["dl"](dl))

    def __call__(self, ham: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        s = {m: self.kal[m](x) for m, x in ham.items()}
        if "ml" in ham and "dl" in ham:
            s["hibrit"] = self.kal["hibrit"](self._ortalama(ham["ml"], ham["dl"]))
        return s

    def sozluk(self) -> dict:
        return {"esik": self.esik, "kalibre": {m: k.sozluk() for m, k in self.kal.items()}}

    @classmethod
    def sozlukten(cls, d: dict) -> KararKatmani:
        k = cls()
        k.esik = d["esik"]
        k.kal = {m: Kalibre.sozlukten(x) for m, x in d["kalibre"].items()}
        return k
