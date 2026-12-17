"""Eğitilmiş modellerin kaydı, yüklenmesi ve uçuş sırasında adım adım çalıştırılması.

Pickle kullanılmaz: pickle dosyası açılırken içindeki kodu çalıştırabilir. LightGBM metin, ağ
ağırlıkları weights_only, ayarlar JSON olarak saklanır.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from . import degerlendir as dg
from .dl import AYGIT, TCN, DerinAg, Otokodlayici
from .fizik import KANALLAR, FizikKurali
from .karar import KararKatmani
from .ml import GradyanArtirma
from .ucus import DT, HZ, Ucus

SIRA = ("fizik", "oto", "ml", "dl", "hibrit")

GUVENLI, DOGRULANAMIYOR, ALARM = "güvenli", "doğrulanamıyor", "ALARM"
YENIDEN_DOGRULAMA_SN = 10.0  # boşluktan sonra kesintisiz ve tutarlı geçmesi gereken süre
EN_UZUN_BOSLUK_SN = 10.0  # daha uzun boşlukta IMU tahmini konumu doğrulamaya yetmez


@dataclass
class Paket:
    modeller: dict
    karar: KararKatmani

    def kanal_skorlari(self, u: Ucus, adlar=("fizik", "oto", "ml", "dl")) -> dict[str, np.ndarray]:
        return self.karar({m: self.modeller[m].skor(u) for m in adlar})

    def skorlar(self, u: Ucus) -> dict[str, np.ndarray]:
        """Her yöntem için (n,) alarm skoru."""
        return {m: s.max(axis=1) for m, s in self.kanal_skorlari(u).items()}

    def kaydet(self, klasor: Path) -> None:
        klasor = Path(klasor)
        klasor.mkdir(parents=True, exist_ok=True)
        m = self.modeller
        for ad, agac in zip(KANALLAR, m["ml"].agaclar, strict=True):
            (klasor / f"ml_{ad}.txt").write_text(agac.model_to_string(), encoding="utf-8", newline="\n")
        torch.save(m["dl"].ag_.state_dict(), klasor / "dl.pt")
        torch.save(m["oto"].ag_.state_dict(), klasor / "oto.pt")
        ayar = {"fizik_olcek": m["fizik"].olcek_.tolist(), "karar": self.karar.sozluk()}
        (klasor / "ayar.json").write_text(json.dumps(ayar, indent=1), encoding="utf-8")


def yukle(klasor: Path) -> Paket:
    klasor = Path(klasor)
    ayar = json.loads((klasor / "ayar.json").read_text(encoding="utf-8"))
    fizik, ml, dl, oto = FizikKurali(), GradyanArtirma(), DerinAg(), Otokodlayici()
    fizik.olcek_ = np.array(ayar["fizik_olcek"])
    ml.agaclar = [lgb.Booster(model_str=(klasor / f"ml_{ad}.txt").read_text(encoding="utf-8")) for ad in KANALLAR]
    dl.ag_, oto.ag_ = TCN().to(AYGIT), Otokodlayici.ag_kur()
    for model, ad in ((dl, "dl"), (oto, "oto")):
        model.ag_.load_state_dict(torch.load(klasor / f"{ad}.pt", map_location=AYGIT, weights_only=True))
        model.ag_.eval()
    return Paket({"fizik": fizik, "oto": oto, "ml": ml, "dl": dl}, KararKatmani.sozlukten(ayar["karar"]))


class Izleyici:
    """Uçuş sırasında her 0,2 saniyede bir çağrılır ve GPS'in durumunu döndürür.

    Şüphede güvenli demez: bozuk ölçüm, veri boşluğu ve hesaplanamayan skor "doğrulanamıyor" verir.
    Boşluktan sonra GPS, IMU ile tahmin edilen yerden uzakta çıkarsa alarm çalar. Alarm açık kalır.
    """

    def __init__(self, paket: Paket):
        self.paket = paket
        self.satir: list[tuple] = []
        self.skorlar: list[float] = []
        self.alarm = False
        self.neden = ""
        self._son = None  # boşluktan önceki son güvenilir (konum, hız)
        self._tahmin = np.zeros((2, 2))  # boşluk boyunca IMU ile ilerletilen konum ve hız farkı
        self._bosluk = 0  # süren boşluğun adım sayısı
        self._temiz = 0  # boşluktan beri kesintisiz geçen adım

    def _bosluk_denetimi(self, konum: np.ndarray, hiz: np.ndarray) -> bool:
        """GPS geri geldiğinde konum ve hız, IMU tahminiyle uyuşuyor mu?"""
        sure = self._bosluk * DT
        if self._son is None:
            return True
        konum_fark = np.hypot(*(konum - self._son[0] - self._son[1] * sure - self._tahmin[0]))
        hiz_fark = np.hypot(*(hiz - self._son[1] - self._tahmin[1]))
        return konum_fark <= 3.0 + 0.25 * sure**2 and hiz_fark <= 1.5 + 0.5 * sure

    def ekle(self, t: float, konum, hiz, dv_imu, gecerli: bool) -> str:
        """gecerli: bu ölçüm taze mi? Kesinti sırasında False verilir; ilk ölçüm için True olmalıdır."""
        konum, hiz, dv = (np.asarray(x, dtype=float) for x in (konum, hiz, dv_imu))
        imu_var = bool(np.isfinite(dv).all())
        dv = dv if imu_var else np.zeros(2)
        saglam = bool(gecerli) and imu_var and bool(np.isfinite(np.r_[t, konum, hiz]).all())

        if saglam:
            if self._bosluk and not self._bosluk_denetimi(konum, hiz):
                self._cal("GPS boşluktan sonra beklenmeyen bir yerde döndü")
            if self._bosluk * DT > EN_UZUN_BOSLUK_SN:
                self._temiz = -int(YENIDEN_DOGRULAMA_SN * HZ)
            boslukta, self._bosluk = self._bosluk > 0, 0
            self._tahmin[:] = 0
            self._temiz += 1
        else:
            boslukta = True
            self._bosluk += 1
            self._temiz = min(self._temiz, 0)
            self._tahmin[0] += self._tahmin[1] * DT + 0.5 * dv * DT
            self._tahmin[1] += dv
            if self.satir:  # bozuk değer geçmişe karışmasın
                konum, hiz = np.array(self.satir[-1][1:3]), np.array(self.satir[-1][3:5])
            else:
                konum, hiz = np.zeros(2), np.zeros(2)
        if saglam:
            self._son = (konum, hiz)
        self.satir.append((t, *konum, *hiz, *dv, saglam and not boslukta and bool(self.satir)))

        skor = self._skor()
        self.skorlar.append(skor)
        if dg.ilk_alarm(np.array(self.skorlar[-dg.ONAY_PENCERE :]), self.paket.karar.esik["hibrit"]) is not None:
            self._cal("GPS, IMU ile uyuşmuyor")
        if self.alarm:
            return ALARM
        if not saglam or self._temiz < YENIDEN_DOGRULAMA_SN * HZ or not np.isfinite(skor):
            return DOGRULANAMIYOR
        return GUVENLI

    def _cal(self, neden: str) -> None:
        if not self.alarm:
            self.alarm, self.neden = True, neden

    def _skor(self) -> float:
        x = np.array(self.satir, dtype=float)
        n = len(x)
        u = Ucus("canli", "", "canli", x[:, 0], x[:, 1:3], x[:, 3:5], x[:, 5:7], x[:, 7] > 0.5,
                 np.zeros(n, bool), np.zeros((n, 2)))  # fmt: skip
        ham = {m: self.paket.modeller[m].son_skor(u) for m in ("ml", "dl")}
        return float(self.paket.karar(ham)["hibrit"].max())
