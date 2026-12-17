"""ML modelinin pencere özellikleri ve eğitim hedefi.

Uçuş süresi ve mutlak konum bilerek yoktur: model saldırıyı değil uçuşun neresinde olduğunu öğrenmesin.
Bütün özellikler yalnızca geçmişi kullanır.
"""

from __future__ import annotations

import numpy as np

from .fizik import PENCERELER_SN, artiklar, kayan_toplam, pencere_normlari
from .ucus import DT, HZ, Ucus

KUYRUK_ETIKET_SN = 10.0
EN_AZ_KAYMA_M = 0.5


def _adlar() -> list[str]:
    a = [f"{r}_{w}sn" for r in ("kh", "hi", "hi_egilimsiz") for w in PENCERELER_SN]
    a += ["hi_cift_20sn", "kh_gurultu", "hi_gurultu", "surat", "ivme", "donus"]
    return a


ADLAR = _adlar()


def ust_ortalama(x: np.ndarray, sure_sn: float) -> np.ndarray:
    """Üstel hareketli ortalama. k. değer yalnızca k'dan önceki örnekleri görür."""
    a = DT / sure_sn
    y = np.zeros_like(x)
    for k in range(1, len(x)):
        y[k] = y[k - 1] + a * (x[k - 1] - y[k - 1])
    return y


def ozellikler(u: Ucus) -> np.ndarray:
    r_kh, r_hi = artiklar(u)
    egilim = ust_ortalama(r_hi, 60.0)
    cift = np.hypot(*kayan_toplam(kayan_toplam(r_hi, int(20 * HZ)) * DT, int(20 * HZ)).T)
    ivme = np.hypot(*kayan_toplam(u.dv_imu, int(HZ)).T)
    yon = np.column_stack([u.hiz[:, 0], u.hiz[:, 1]]) / (np.hypot(*u.hiz.T)[:, None] + 0.5)
    onceki = yon[np.maximum(np.arange(len(u)) - int(HZ), 0)]
    return np.column_stack(
        [
            pencere_normlari(r_kh),
            pencere_normlari(r_hi),
            pencere_normlari(r_hi - egilim),
            cift,
            np.sqrt(ust_ortalama((r_kh**2).sum(1, keepdims=True), 30.0)),
            np.sqrt(ust_ortalama((r_hi**2).sum(1, keepdims=True), 30.0)),
            np.hypot(*u.hiz.T),
            ivme,
            yon[:, 0] * onceki[:, 1] - yon[:, 1] * onceki[:, 0],
        ]
    ).astype(np.float32)


def hedef(u: Ucus) -> tuple[np.ndarray, np.ndarray]:
    """(etiket, ağırlık). Kayma bittikten bir süre sonra sensörlerde iz kalmaz; o adımlar eğitime girmez."""
    buyukluk = np.hypot(*u.kayma.T)
    y = u.saldiri & (buyukluk > EN_AZ_KAYMA_M)
    kayiyor = np.abs(np.diff(buyukluk, prepend=0)) > 1e-6
    son = np.flatnonzero(kayiyor)
    w = np.ones(len(u), dtype=np.float32)
    w[u.saldiri & ~y] = 0  # başladı ama henüz ölçülebilir değil
    if len(son):
        w[u.t > u.t[son[-1]] + KUYRUK_ETIKET_SN] = 0
    return y.astype(np.float32), w
