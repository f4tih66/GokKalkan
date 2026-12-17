"""Alarm kuralı, uçuş düzeyinde ölçütler ve plan/araç bazlı bölme."""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.metrics import roc_auc_score

from .ucus import DT, Ucus

ONAY, ONAY_PENCERE = 4, 5  # son 5 adımın en az 4'ü eşiği geçmeli
HEDEF_YANLIS_ALARM = 0.05  # saldırısız uçuşların en fazla bu oranında alarm


def kilitli_mi(grup: str, oran: float = 0.25) -> bool:
    """Araç kimliğinin özetine göre sabit test ayrımı. Veri büyüse de kimse taraf değiştirmez."""
    return int(hashlib.sha256(("kilit:" + grup).encode()).hexdigest(), 16) % 1000 < oran * 1000


def onayli_skor(skor: np.ndarray) -> np.ndarray:
    """Her adımda, alarmın çalması için eşiğin en fazla ne olabileceği. Nedenseldir."""
    d = np.concatenate([np.full(ONAY_PENCERE - 1, -np.inf), skor])
    p = np.lib.stride_tricks.sliding_window_view(d, ONAY_PENCERE)
    return np.sort(p, axis=1)[:, ONAY_PENCERE - ONAY]


def esik_sec(normal_skorlar: list[np.ndarray], oran: float = HEDEF_YANLIS_ALARM) -> float:
    """Normal uçuşların en fazla `oran` kadarında alarm çaldıran en küçük eşik."""
    tepe = np.sort([onayli_skor(s).max() for s in normal_skorlar])[::-1]
    return float(np.nextafter(tepe[int(np.floor(oran * len(tepe)))], np.inf))


def ilk_alarm(skor: np.ndarray, esik: float) -> int | None:
    i = np.flatnonzero(onayli_skor(skor) >= esik)
    return int(i[0]) if len(i) else None


def ucus_sonucu(u: Ucus, skor: np.ndarray, esik: float) -> dict:
    """Saldırılı bir uçuşun sonucu. Saldırıdan önce çalan alarm tespit sayılmaz."""
    bas = int(np.argmax(u.saldiri))
    k = ilk_alarm(skor, esik)
    erken = k is not None and k < bas
    tespit = k is not None and not erken
    return {
        "tespit": tespit,
        "erken": erken,
        "gecikme_sn": (k - bas) * DT if tespit else np.nan,
        "kayma_m": float(np.hypot(*u.kayma[k])) if tespit else np.nan,
    }


def adim_auroc(ciftler: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """(skor, etiket, ağırlık) üçlülerinden adım düzeyinde AUROC; ağırlığı 0 olan adımlar dışarıda."""
    s, y, w = (np.concatenate(p) for p in zip(*ciftler, strict=True))
    return float(roc_auc_score(y[w > 0], s[w > 0]))


def guven_araligi(deger: np.ndarray, grup: np.ndarray, rng: np.random.Generator, n: int = 2000):
    """Grup (araç/plan) düzeyinde yeniden örneklemeyle ortalamanın %95 güven aralığı."""
    _, kod = np.unique(grup, return_inverse=True)
    toplam, adet = np.bincount(kod, deger), np.bincount(kod)
    sec = rng.integers(0, len(adet), (n, len(adet)))
    return tuple(np.percentile(toplam[sec].sum(1) / adet[sec].sum(1), [2.5, 97.5]).tolist())


def tani_mi(grup: str) -> bool:
    """Simülasyon planlarının yarısı hata ayıklamaya ayrılır; diğer yarısı son dış testtir."""
    return int(hashlib.sha256(("tani:" + grup).encode()).hexdigest(), 16) % 2 == 0
