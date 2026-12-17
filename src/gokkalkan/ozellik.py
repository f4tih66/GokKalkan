"""ML modelinin pencere özellikleri ve eğitim hedefi.

Uçuş süresi ve mutlak konum bilerek yoktur: model saldırıyı değil uçuşun neresinde olduğunu öğrenmesin.
Bütün özellikler yalnızca geçmişi kullanır.
"""

from __future__ import annotations

import numpy as np

from .fizik import (
    KANALLAR,
    PENCERELER_SN,
    TIPIK_HI,
    TIPIK_KH,
    artiklar,
    kayan_toplam,
    olagan_gurultu,
    pencere_normlari,
    ust_ortalama,
    yon_duzeltmeli_artik,
)
from .ucus import DT, HZ, Ucus

KUYRUK_ETIKET_SN = 10.0
EN_AZ_KAYMA_M = 0.5


def _adlar() -> list[str]:
    a = [f"{r}_{w}sn" for r in ("kh", "hi", "hi_egilimsiz", "hi_duzeltilmis") for w in PENCERELER_SN]
    a += [f"{r}_oran_{w}sn" for r in ("kh", "hi", "hi_duz") for w in PENCERELER_SN]
    a += ["hi_cift_20sn", "kh_gurultu", "hi_gurultu", "surat", "ivme", "donus", "imu_uyum"]
    return a


ADLAR = _adlar()
# Kanal başına görülen özellikler. Konum-hız çelişkisi tek başına kanıttır; gürültülü bir IMU onu gölgelememeli.
KANAL_SUTUN = {
    "konum": [i for i, a in enumerate(ADLAR) if a.startswith("kh") or a in ("surat", "ivme", "donus")],
    "tutarli": list(range(len(ADLAR))),
}


def ozellikler(u: Ucus) -> np.ndarray:
    r_kh, r_hi = artiklar(u)
    egilim = ust_ortalama(r_hi, 60.0)
    cift = np.hypot(*kayan_toplam(kayan_toplam(r_hi, int(20 * HZ)) * DT, int(20 * HZ)).T)
    ivme = np.hypot(*kayan_toplam(u.dv_imu, int(HZ)).T)
    yon = np.column_stack([u.hiz[:, 0], u.hiz[:, 1]]) / (np.hypot(*u.hiz.T)[:, None] + 0.5)
    onceki = yon[np.maximum(np.arange(len(u)) - int(HZ), 0)]
    r_duz, uyum = yon_duzeltmeli_artik(u)
    duz = pencere_normlari(r_duz)
    kh, hi = pencere_normlari(r_kh), pencere_normlari(r_hi - egilim)
    return np.column_stack(
        [
            kh,
            pencere_normlari(r_hi),
            hi,
            duz,
            kh / olagan_gurultu(kh, TIPIK_KH),
            hi / olagan_gurultu(hi, TIPIK_HI),
            duz / olagan_gurultu(duz, TIPIK_HI),
            cift,
            olagan_gurultu(np.hypot(*r_kh.T)[:, None], 0.02),
            olagan_gurultu(np.hypot(*r_hi.T)[:, None], 0.1),
            np.hypot(*u.hiz.T),
            ivme,
            yon[:, 0] * onceki[:, 1] - yon[:, 1] * onceki[:, 0],
            uyum,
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


def kanal_hedefi(u: Ucus, tur: str | None) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) etiket ve ağırlık. Bir türün saldırısı, diğer türün kanalında ne örnek ne karşı örnektir."""
    y, w = hedef(u)
    ky, kw = np.zeros((len(u), 2), np.float32), np.repeat(w[:, None], 2, axis=1)
    if tur is not None:
        j = KANALLAR.index(tur)
        ky[:, j] = y
        kw[u.saldiri, 1 - j] = 0
    return ky, kw
