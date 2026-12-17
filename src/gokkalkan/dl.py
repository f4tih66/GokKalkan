"""Derin öğrenme: nedensel evrişimli ağ (denetimli) ve otokodlayıcı (yalnızca normal uçuşla)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .fizik import artiklar, kayan_toplam, ust_ortalama, yon_duzeltmeli_artik
from .ozellik import kanal_hedefi
from .saldiri import rastgele, uygula
from .ucus import HZ, Ucus

AYGIT = "cuda" if torch.cuda.is_available() else "cpu"
ALICI_ALAN = 255  # adım
OLCEK = np.array([0.05, 0.05, 0.1, 0.1, 5.0, 5.0, 0.3, 0.3, 0.1, 0.1, 0.3, 0.3], dtype=np.float32)


def kanallar(u: Ucus) -> np.ndarray:
    """(12, n): artıklar, hız, IMU hız değişimi, yön düzeltmeli artık ve onun gürültüye oranı.

    Son çift, artığı uçuşun en az 10 saniye önceki olağan gürültüsüne böler: titreşimli bir İHA ile
    temiz bir İHA ağa aynı ölçekte görünür. Aşırı değerler kırpılır.
    """
    r_kh, r_hi = artiklar(u)
    r_duz = yon_duzeltmeli_artik(u)[0]
    guc = np.hypot(*kayan_toplam(r_duz, int(HZ)).T)[:, None]
    gecikmeli = np.vstack([np.zeros((int(10 * HZ), 1)), guc])[: len(guc)]
    gurultu = np.sqrt(np.maximum(ust_ortalama(gecikmeli**2, 60.0), 0))
    imu = np.where(u.gecerli[:, None], u.dv_imu, 0)
    x = np.hstack([r_kh, r_hi, u.hiz, imu, r_duz, r_duz / (0.05 + gurultu)])
    return np.clip(x / OLCEK, -20, 20).T.astype(np.float32)


def dondur(x: torch.Tensor, aci: torch.Tensor, ayna: torch.Tensor) -> torch.Tensor:
    """Doğu-kuzey çiftlerini döndürür ve aynalar: ağ pusula yönünü ezberlemesin."""
    b, c, n = x.shape
    cift = x.view(b, c // 2, 2, n)
    e, k = cift[:, :, 0], cift[:, :, 1] * ayna.view(b, 1, 1)
    cos, sin = torch.cos(aci).view(b, 1, 1), torch.sin(aci).view(b, 1, 1)
    return torch.stack([cos * e - sin * k, sin * e + cos * k], dim=2).view(b, c, n)


class NedenselBlok(nn.Module):
    def __init__(self, k: int, adim: int, birak: float):
        super().__init__()
        self.dolgu = 2 * adim
        self.conv = nn.Conv1d(k, 2 * k, 3, dilation=adim)
        self.cikis = nn.Conv1d(k, k, 1)
        self.birak = nn.Dropout(birak)

    def forward(self, x):
        h = nn.functional.glu(self.conv(nn.functional.pad(x, (self.dolgu, 0))), dim=1)
        return x + self.birak(self.cikis(h))


class TCN(nn.Module):
    """Alıcı alan: 1 + 2 * (1 + 2 + ... + 64) = 255 adım, yaklaşık 51 saniye."""

    def __init__(self, kanal: int = 12, k: int = 32, katman: int = 7, birak: float = 0.1):
        super().__init__()
        self.giris = nn.Conv1d(kanal, k, 1)
        self.bloklar = nn.Sequential(*[NedenselBlok(k, 2**i, birak) for i in range(katman)])
        self.cikis = nn.Conv1d(k, 2, 1)

    def forward(self, x):
        return self.cikis(torch.relu(self.bloklar(self.giris(x))))


class DerinAg:
    ad = "DL (TCN)"

    def __init__(self, adim: int = 1500, yigin: int = 32, uzunluk: int = 450, tohum: int = 0):
        self.adim, self.yigin, self.uzunluk, self.tohum = adim, yigin, uzunluk, tohum

    def _ornek(self, normal: list[Ucus], rng: np.random.Generator):
        u = normal[rng.integers(len(normal))]
        tur = None
        if rng.random() < 0.75:  # zor olan tür daha sık gösterilir
            s = rastgele(u, rng, "tutarli" if rng.random() < 0.65 else "konum")
            u, tur = uygula(u, s), s.tur
        y, w = (a.T for a in kanal_hedefi(u, tur))
        n, m = len(u), self.uzunluk
        bas = int(rng.integers(0, max(n - m, 0) + 1))
        dilim = slice(bas, bas + m)
        x, y, w = kanallar(u)[:, dilim], y[:, dilim], w[:, dilim]
        ek = m - x.shape[1]
        return np.pad(x, ((0, 0), (0, ek))), np.pad(y, ((0, 0), (0, ek))), np.pad(w, ((0, 0), (0, ek)))

    def fit(self, normal: list[Ucus]) -> DerinAg:
        torch.manual_seed(self.tohum)
        rng = np.random.default_rng(self.tohum)
        self.ag_ = TCN().to(AYGIT)
        opt = torch.optim.AdamW(self.ag_.parameters(), lr=2e-3, weight_decay=1e-2)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=self.adim)
        self.ag_.train()
        for _ in range(self.adim):
            parti = [self._ornek(normal, rng) for _ in range(self.yigin)]
            x, y, w = (torch.from_numpy(np.stack(p)).to(AYGIT) for p in zip(*parti, strict=True))
            aci = torch.rand(len(x), device=AYGIT) * 2 * np.pi
            ayna = torch.where(torch.rand(len(x), device=AYGIT) < 0.5, -1.0, 1.0)
            kayip = nn.functional.binary_cross_entropy_with_logits(
                self.ag_(dondur(x, aci, ayna)), y, weight=w, reduction="sum"
            ) / w.sum().clamp(min=1)
            opt.zero_grad()
            kayip.backward()
            nn.utils.clip_grad_norm_(self.ag_.parameters(), 1.0)
            opt.step()
            plan.step()
        self.ag_.eval()
        return self

    @torch.no_grad()
    def skor(self, u: Ucus) -> np.ndarray:
        return self._ileri(kanallar(u))

    @torch.no_grad()
    def son_skor(self, u: Ucus) -> np.ndarray:
        """Yalnızca son adımın skoru, (1, 2). Ağ alıcı alanından eskisini zaten görmez."""
        return self._ileri(kanallar(u)[:, -ALICI_ALAN:])[-1:]

    def _ileri(self, x: np.ndarray) -> np.ndarray:
        return self.ag_(torch.from_numpy(np.ascontiguousarray(x)[None]).to(AYGIT))[0].T.cpu().numpy().astype(float)


class Otokodlayici:
    """Son 20 saniyenin artıklarını sıkıştırıp geri kurar; kuramadığı yer anormaldir."""

    ad = "Denetimsiz DL (otokodlayıcı)"
    pencere = int(20 * HZ)

    def __init__(self, adim: int = 3000, yigin: int = 512, tohum: int = 0):
        self.adim, self.yigin, self.tohum = adim, yigin, tohum

    @classmethod
    def ag_kur(cls) -> nn.Module:
        d = 4 * cls.pencere
        return nn.Sequential(
            nn.Flatten(), nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 12), nn.GELU(),
            nn.Linear(12, 128), nn.GELU(), nn.Linear(128, d),
        ).to(AYGIT)  # fmt: skip

    def _pencereler(self, u: Ucus) -> np.ndarray:
        """(n, 4, pencere): artıkların pencere içindeki birikimli toplamı."""
        x = np.cumsum(np.hstack(artiklar(u)) / [0.2, 0.2, 0.5, 0.5], axis=0)
        x = np.vstack([np.zeros((self.pencere, 4)), x])
        p = np.lib.stride_tricks.sliding_window_view(x, self.pencere + 1, axis=0)
        return np.clip(p[:, :, 1:] - p[:, :, :1], -50, 50).astype(np.float32)

    def fit(self, normal: list[Ucus]) -> Otokodlayici:
        torch.manual_seed(self.tohum)
        x = torch.from_numpy(np.concatenate([self._pencereler(u)[::5] for u in normal])).to(AYGIT)
        self.ag_ = self.ag_kur()
        opt = torch.optim.AdamW(self.ag_.parameters(), lr=1e-3, weight_decay=1e-3)
        for _ in range(self.adim):
            p = x[torch.randint(len(x), (self.yigin,), device=AYGIT)]
            aci = torch.rand(len(p), device=AYGIT) * 2 * np.pi
            p = dondur(p, aci, torch.ones_like(aci))
            kayip = nn.functional.smooth_l1_loss(self.ag_(p), p.flatten(1))
            opt.zero_grad()
            kayip.backward()
            opt.step()
        self.ag_.eval()
        return self

    @torch.no_grad()
    def skor(self, u: Ucus) -> np.ndarray:
        x = torch.from_numpy(self._pencereler(u)).to(AYGIT)
        hata = (self.ag_(x).view_as(x) - x) ** 2
        kanal = torch.stack([hata[:, :2].mean((1, 2)), hata[:, 2:].mean((1, 2))], dim=1)
        return torch.log1p(kanal).cpu().numpy().astype(float)
