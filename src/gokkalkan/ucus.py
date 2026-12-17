"""Bütün veri kaynaklarının dönüştürüldüğü ortak uçuş biçimi.

Her uçuş 5 Hz'lik adımlara indirgenir. Mutlak konum saklanmaz: konum, kalkış noktasına göre metredir.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HZ = 5.0
DT = 1.0 / HZ
YERCEKIMI = 9.80665
DUNYA_R = 6_371_000.0
BOSLUK_SN = 0.6  # bundan uzun veri boşluğunda fizik karşılaştırması sıfırlanır


@dataclass(frozen=True)
class Ucus:
    """k. adımdaki dv_imu, (t[k-1], t[k]] aralığında IMU'dan toplanan hız değişimidir."""

    kimlik: str
    grup: str  # bölme birimi: uçuş planı (simülasyon) ya da araç (gerçek)
    kaynak: str
    t: np.ndarray  # (n,) saniye
    konum: np.ndarray  # (n, 2) doğu, kuzey [m], GPS'in bildirdiği
    hiz: np.ndarray  # (n, 2) doğu, kuzey [m/s], GPS'in bildirdiği
    dv_imu: np.ndarray  # (n, 2) [m/s]
    gecerli: np.ndarray  # (n,) bool, bir önceki adımla kesintisiz mi
    saldiri: np.ndarray  # (n,) bool
    kayma: np.ndarray  # (n, 2) GPS konumundaki sahte kayma [m], bilinmiyorsa 0

    def __len__(self) -> int:
        return len(self.t)

    def kes(self, n: int) -> Ucus:
        """Uçuşun ilk n adımı. Nedensellik testlerinde kullanılır."""
        alanlar = ("t", "konum", "hiz", "dv_imu", "gecerli", "saldiri", "kayma")
        return replace(self, **{a: getattr(self, a)[:n] for a in alanlar})

    def kaydet(self, klasor: Path) -> Path:
        yol = Path(klasor) / f"{self.kimlik}.npz"
        np.savez_compressed(yol, **self.__dict__)
        return yol


def yukle(yol: Path) -> Ucus:
    with np.load(yol, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("kimlik", "grup", "kaynak"):
        d[k] = str(d[k])
    return Ucus(**d)


def hepsini_yukle(klasor: Path) -> list[Ucus]:
    return [yukle(p) for p in sorted(Path(klasor).glob("*.npz"))]


def enlem_boylam_metre(enlem_deg: np.ndarray, boylam_deg: np.ndarray) -> np.ndarray:
    """İlk noktaya göre (doğu, kuzey) metre."""
    e0, b0 = np.radians(enlem_deg[0]), np.radians(boylam_deg[0])
    kuzey = (np.radians(enlem_deg) - e0) * DUNYA_R
    dogu = (np.radians(boylam_deg) - b0) * DUNYA_R * np.cos(e0)
    return np.column_stack([dogu, kuzey])


def govdeden_dunyaya(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Gövde eksenindeki vektörleri kuaterniyonla dünya eksenine çevirir."""
    q = q_wxyz / np.linalg.norm(q_wxyz, axis=1, keepdims=True)
    w, u = q[:, :1], q[:, 1:]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def kumulatif_integral(t: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Yamuk kuralıyla kümülatif integral, ilk değer 0."""
    ara = 0.5 * (a[1:] + a[:-1]) * np.diff(t)[:, None]
    return np.vstack([np.zeros((1, a.shape[1])), np.cumsum(ara, axis=0)])


def sutun_interp(t: np.ndarray, tp: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(t, tp, x[:, j]) for j in range(x.shape[1])])


def en_buyuk_bosluk(t_izgara: np.ndarray, t_ham: np.ndarray) -> np.ndarray:
    """Her (t[k-1], t[k]] aralığına değen en uzun ham örnekleme boşluğu [s]."""
    fark = np.diff(t_ham)
    sonuc = np.zeros(len(t_izgara))
    for i in np.flatnonzero(fark > DT):
        ilk = np.searchsorted(t_izgara, t_ham[i], side="right")
        son = np.searchsorted(t_izgara, t_ham[i + 1], side="left")
        sonuc[ilk : son + 1] = np.maximum(sonuc[ilk : son + 1], fark[i])
    return sonuc
