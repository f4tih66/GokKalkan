"""Fizik katmanı: üç bağımsız hareket ölçümünün birbirini doğrulayıp doğrulamadığına bakar.

r_kh = konum değişimi - hızın integrali        (GPS konumu ile GPS hızı)
r_hi = hız değişimi - ivmenin integrali        (GPS hızı ile IMU)

Yalnızca konumu kaydıran saldırgan r_kh'yi, hızı da tutarlı sahteleyen saldırgan r_hi'yi bozar.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .ucus import DT, HZ, Ucus

PENCERELER_SN = (1, 2, 5, 10, 20, 40)
KANALLAR = ("konum", "tutarli")  # skor sütunları: hangi saldırı türünün izi


def artiklar(u: Ucus) -> tuple[np.ndarray, np.ndarray]:
    """(r_kh [m], r_hi [m/s]), ikisi de (n, 2).

    Veri boşluğunda artık hesaplanamaz ve 0 yazılır. Bu "güvenli" demek değildir: boşluğu
    paket.Izleyici ayrıca denetler ve GPS yeniden doğrulanana kadar güvenli durumu vermez.
    """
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


def ust_ortalama(x: np.ndarray, sure_sn: float) -> np.ndarray:
    """Üstel hareketli ortalama. k. değer yalnızca k'dan önceki örnekleri görür."""
    a = DT / sure_sn
    return lfilter([0, a], [1, a - 1], x, axis=0)


# Olağan gerçek uçuşta, PENCERELER_SN uzunluğundaki artık toplamlarının tipik büyüklüğü
TIPIK_KH = np.array([0.07, 0.1, 0.2, 0.3, 0.5, 0.8])
TIPIK_HI = np.array([0.18, 0.27, 0.5, 0.9, 1.3, 1.8])
ONSEL_AGIRLIK = 0.15


def olagan_gurultu(buyukluk: np.ndarray, tipik: np.ndarray | float) -> np.ndarray:
    """Her adım için, aynı uçuşun en az 10 saniye önceki olağan gürültüsü.

    Uçuşun başında geçmiş yoktur; kestirim sıfırdan değil tipik değerden başlar. Yoksa ilk dakikada
    sıradan gürültü bile olağanın katlarca üstünde görünür.
    """
    n, gecikme = len(buyukluk), int(10 * HZ)
    agirlik = ust_ortalama(np.ones((n, 1)), 60.0)
    guc = ust_ortalama(buyukluk**2, 60.0) + ONSEL_AGIRLIK * np.square(tipik)
    g = np.sqrt(np.maximum(guc, 0) / (agirlik + ONSEL_AGIRLIK))
    bas = np.broadcast_to(np.asarray(tipik, dtype=float), (gecikme, buyukluk.shape[1]))
    return np.vstack([bas, g])[:n]


def yon_duzeltmeli_artik(u: Ucus) -> tuple[np.ndarray, np.ndarray]:
    """(r, uyum). Pusula hatasını uçuş sırasında kestirip düzelterek hız-IMU artığını yeniden hesaplar.

    Pusula yanlışsa IMU ivmesi yanlış yöne döner ve saldırı yokken de GPS ile uyuşmaz. Geçmişteki hız
    değişimlerini en iyi eşleyen dönme ve ölçek (karmaşık kazanç) bu farkı giderir. uyum, iki
    kaynağın geçmişteki korelasyonudur (0-1): düşükse IMU bu uçuşta iyi bir tanık değildir.
    """
    dv = np.diff(u.hiz, axis=0, prepend=u.hiz[:1])
    g = np.where(u.gecerli, 1.0, 0.0)
    ham_a, ham_b = (dv @ [1, 1j]) * g, (u.dv_imu @ [1, 1j]) * g
    b = ham_b - ust_ortalama(ham_b, 60.0)
    a1, b1 = (kayan_toplam(z[:, None], int(HZ))[:, 0] for z in (ham_a, b))
    sure = 120.0
    ab = ust_ortalama(a1 * b1.conj(), sure)
    aa, bb = ust_ortalama(np.abs(a1) ** 2, sure), ust_ortalama(np.abs(b1) ** 2, sure)
    on = 0.02  # önsel: kanıt birikene kadar düzeltme yapılmaz (kazanç 1)
    r = ham_a - (ab + on) / (bb + on) * b
    return np.column_stack([r.real, r.imag]), np.abs(ab) / np.sqrt(aa * bb + 1e-9)


class FizikKurali:
    """Öğrenmesiz taban çizgisi: toplam artıkları normal uçuştaki yayılımlarına oranlar."""

    ad = "Fizik kuralı"

    def fit(self, normal: list[Ucus]) -> FizikKurali:
        toplam = [np.stack([pencere_normlari(r) for r in artiklar(u)], axis=1) for u in normal]
        self.olcek_ = np.sqrt(np.mean(np.concatenate(toplam) ** 2, axis=0)) + 1e-9  # (kanal, pencere)
        return self

    def skor(self, u: Ucus) -> np.ndarray:
        toplam = np.stack([pencere_normlari(r) for r in artiklar(u)], axis=1)
        return (toplam / self.olcek_).max(axis=2)
