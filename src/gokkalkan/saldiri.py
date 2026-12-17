"""Normal uçuş kaydına gizli GPS aldatma ekler.

Varsayım: kontrolcü, GPS'e göre rotasını iyi izler. GPS o(t) kadar kaydırılırsa GPS'in gösterdiği yol
planla aynı kalır, aracın gerçek yolu -o(t) kadar sapar. Bu durumda:

- "konum" saldırısında GPS hızı sahtelenmez ve gerçek hızı gösterir: hız -o'(t), IMU -o''(t) değişir.
- "tutarli" saldırıda GPS hızı da sahtelenir ve planla uyumlu kalır: yalnızca IMU -o''(t) değişir.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .ucus import DT, Ucus

TURLER = ("konum", "tutarli")
ISINMA_SN = 30.0  # test saldırıları bundan önce başlamaz
ERKEN_ORAN = 0.35
KUYRUK_SN = 45.0  # saldırıdan sonra uçuşta en az bu kadar süre kalır


@dataclass(frozen=True)
class Saldiri:
    tur: str
    baslangic: float  # [s]
    hiz: float  # kayma hızı [m/s]
    rampa: float  # kayma hızına ulaşma süresi [s]
    hedef: float  # toplam kayma [m]
    yon: float  # [rad]


def rastgele(
    u: Ucus,
    rng: np.random.Generator,
    tur: str | None = None,
    hiz: float | None = None,
    erken: float = 0.0,
) -> Saldiri:
    """erken: saldırının ilk 30 saniyede başlama olasılığı. Eğitimde kullanılır; sıfır olursa model
    "uçuş yeni başladıysa saldırı yoktur" kestirmesini öğrenir."""
    if erken and rng.random() < erken:
        baslangic = rng.uniform(0.5, ISINMA_SN)
    else:
        baslangic = rng.uniform(ISINMA_SN, u.t[-1] - KUYRUK_SN)
    return Saldiri(
        tur=tur or str(rng.choice(TURLER)),
        baslangic=float(baslangic),
        hiz=float(np.exp(rng.uniform(np.log(0.2), np.log(5.0)))) if hiz is None else hiz,
        rampa=float(rng.uniform(0.2, 15.0)),
        hedef=float(rng.uniform(10, 60)),
        yon=float(rng.uniform(-np.pi, np.pi)),
    )


def kayma_hizi(t: np.ndarray, s: Saldiri) -> np.ndarray:
    """Kayma hızı profili: yükseliş, sabit hız, simetrik iniş. Alanı s.hedef kadardır."""
    rampa = min(s.rampa, s.hedef / s.hiz)
    duz = s.hedef / s.hiz - rampa
    tau = t - s.baslangic
    return s.hiz * np.clip(np.minimum(tau / rampa, (2 * rampa + duz - tau) / rampa), 0, 1)


def uygula(u: Ucus, s: Saldiri) -> Ucus:
    if s.tur not in TURLER:
        raise ValueError(f"bilinmeyen saldırı türü: {s.tur}")
    yon = np.array([np.cos(s.yon), np.sin(s.yon)])
    v = kayma_hizi(u.t, s)[:, None] * yon
    dv = np.diff(v, axis=0, prepend=0)
    return replace(
        u,
        hiz=u.hiz - v if s.tur == "konum" else u.hiz,
        dv_imu=u.dv_imu - dv,
        saldiri=u.t >= s.baslangic,
        kayma=np.cumsum(v, axis=0) * DT,
    )
