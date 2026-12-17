"""Fizik katmanı: üç bağımsız hareket ölçümünün birbirini doğrulayıp doğrulamadığına bakar.

r_kh = konum değişimi - hızın integrali        (GPS konumu ile GPS hızı)
r_hi = hız değişimi - ivmenin integrali        (GPS hızı ile IMU)

Yalnızca konumu kaydıran saldırgan r_kh'yi, hızı da tutarlı sahteleyen saldırgan r_hi'yi bozar.
"""

from __future__ import annotations

import numpy as np

from .ucus import DT, HZ, Ucus

PENCERELER_SN = (1, 2, 5, 10, 20, 40)


def artiklar(u: Ucus) -> tuple[np.ndarray, np.ndarray]:
    """(r_kh [m], r_hi [m/s]), ikisi de (n, 2). Boşluktan sonraki adımda 0."""
    n = len(u)
    r_kh, r_hi = np.zeros((n, 2)), np.zeros((n, 2))
    r_kh[1:] = np.diff(u.konum, axis=0) - 0.5 * (u.hiz[1:] + u.hiz[:-1]) * DT
    r_hi[1:] = np.diff(u.hiz, axis=0) - u.dv_imu[1:]
    r_kh[~u.gecerli] = 0
    r_hi[~u.gecerli] = 0
    return r_kh, r_hi


def kayan_toplam(x: np.ndarray, w: int) -> np.ndarray:
    """Son w adımın toplamı (yalnızca geçmiş ve şimdi)."""
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def pencere_normlari(r: np.ndarray) -> np.ndarray:
    """(n, pencere sayısı): her pencerede toplam artığın büyüklüğü."""
    return np.column_stack([np.hypot(*kayan_toplam(r, int(w * HZ)).T) for w in PENCERELER_SN])


class FizikKurali:
    """Öğrenmesiz taban çizgisi: toplam artıkları normal uçuştaki yayılımlarına oranlar."""

    ad = "Fizik kuralı"

    def fit(self, normal: list[Ucus]) -> FizikKurali:
        toplam = [np.hstack([pencere_normlari(r) for r in artiklar(u)]) for u in normal]
        self.olcek_ = np.sqrt(np.mean(np.vstack(toplam) ** 2, axis=0)) + 1e-9
        return self

    def skor(self, u: Ucus) -> np.ndarray:
        return (np.hstack([pencere_normlari(r) for r in artiklar(u)]) / self.olcek_).max(axis=1)
