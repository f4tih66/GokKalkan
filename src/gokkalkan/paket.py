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
EN_UZUN_BOSLUK_SN = 5.0  # daha uzun boşlukta IMU tahmini konumu doğrulamaya yetmez
EN_BUYUK_SAPMA_M = 6.0  # kısa boşlukların tekinde ya da toplamında izin verilen en büyük konum sapması
EN_BUYUK_IVME = 10.0  # [m/s²] yatay
HIZ_GURULTUSU = 0.4  # [m/s] bundan küçük hız farkı sensör gürültüsünden ayırt edilemez
HIZ_PAYI = 0.05  # [m/s²] boşluk uzadıkça IMU hatası için tanınan pay, en çok 0,3 m/s
EN_BUYUK_HIZ_SAPMASI = 3.0  # [m/s] kısa boşluklardaki hız sapmalarının toplamı için sınır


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

    Şüphede güvenli demez:
    - Bozuk ölçüm, veri boşluğu ve hesaplanamayan skor "doğrulanamıyor" verir.
    - GPS, boşluktan sonra IMU ile tahmin edilen yerden uzakta çıkarsa alarm çalar. Boşluklardaki
      sapmalar toplanır; sık ve kısa kesintilerle azar azar kaydırma da yakalanır.
    - Uzun boşluktan sonra GPS kendi kendini doğrulayamaz: konumu_onayla() çağrılana kadar
      "doğrulanamıyor" sürer.
    - Boşlukta kabul edilen hız farkı izlenir; yol açabileceği kayma sınırı aşarsa yeniden onay istenir.
    - Alarm açık kalır.
    """

    def __init__(self, paket: Paket):
        self.paket = paket
        self.satir: list[tuple] = []
        self.skorlar: list[float] = []
        self.alarm = False
        self.neden = ""
        self.onay_gerekli = False
        self._son = None  # son güvenilir (t, konum, hız)
        self._tahmin = np.zeros((2, 2))  # son güvenilir ölçümden beri IMU ile ilerletilen konum ve hız farkı
        self._imu_kayip = False  # son güvenilir ölçümden beri IMU verisi eksildi mi
        self._toplam_sapma = np.zeros((2, 2))  # kısa boşluklardaki konum ve hız sapmalarının toplamı
        self._hiz_kaymasi = np.zeros(2)  # boşluklarda kabul edilen, açıklanamayan hız farkı
        self._olasi_kayma = 0.0  # bu farkın o zamandan beri yol açmış olabileceği konum kayması [m]
        self._temiz = 0  # son boşluktan beri kesintisiz geçen adım

    def konumu_onayla(self) -> None:
        """Operatör ya da bağımsız bir konum kaynağı, uzun boşluktan sonra konumu doğruladığında çağrılır."""
        self.onay_gerekli = False
        self._temiz = 0
        self._olasi_kayma = 0.0  # hız sapması sürüyorsa yeniden birikir ve yeniden onay ister

    def _bosluk_denetimi(self, t: float, konum: np.ndarray, hiz: np.ndarray) -> None:
        t0, konum0, hiz0 = self._son
        sure = t - t0
        sapma = konum - konum0 - hiz0 * sure - self._tahmin[0]
        hiz_sapma = hiz - hiz0 - self._tahmin[1]
        if self._imu_kayip:
            # Tanık yok: yalnızca bir çok rotorlunun yapamayacağı hareketler alarmdır
            if np.hypot(*(hiz - hiz0)) > 1.5 + EN_BUYUK_IVME * sure or (
                np.hypot(*(konum - konum0 - hiz0 * sure)) > 3.0 + 0.5 * EN_BUYUK_IVME * sure**2
            ):
                self._cal("GPS kesintiden sonra fiziksel olarak ulaşılamaz bir yerde ya da hızda döndü")
            # Bu sürede fark edilmeden sınırdan fazla kaymış olabilirse konum dışarıdan onaylanmalı
            self.onay_gerekli |= 0.5 * EN_BUYUK_IVME * sure**2 > EN_BUYUK_SAPMA_M
            return
        buyukluk = np.hypot(*hiz_sapma)
        self._hiz_kaymasi += hiz_sapma * max(0.0, 1 - min(HIZ_PAYI * sure, 0.3) / max(buyukluk, 1e-9))
        if sure > EN_UZUN_BOSLUK_SN:
            # IMU hatası büyüdüğü için küçük sapma bir şey kanıtlamaz, ama büyük sapma hâlâ alarmdır
            self.onay_gerekli = True
            asildi = np.hypot(*sapma) > 3.0 + 0.25 * sure**2 or np.hypot(*hiz_sapma) > 1.5 + 0.5 * sure
        else:
            self._toplam_sapma += [sapma, hiz_sapma]
            konum_toplam, hiz_toplam = np.hypot(*self._toplam_sapma.T)
            asildi = (
                np.hypot(*sapma) > min(1.5 + 0.5 * sure + 0.1 * sure**2, EN_BUYUK_SAPMA_M)
                or np.hypot(*hiz_sapma) > 1.0 + 0.3 * sure
                or konum_toplam > EN_BUYUK_SAPMA_M
                or hiz_toplam > EN_BUYUK_HIZ_SAPMASI
            )
        if asildi:
            self._cal("GPS kesintiden sonra beklenmeyen bir yerde ya da hızda döndü")

    def ekle(self, t: float, konum, hiz, dv_imu, gecerli: bool) -> str:
        """gecerli: bu ölçüm taze mi? Kesinti sırasında False verilir; ilk ölçüm için True olmalıdır.

        IMU da yoksa dv_imu için NaN verilir. Tehdit modelinde saldırgan IMU'yu kesemez.
        """
        konum, hiz, dv = (np.asarray(x, dtype=float) for x in (konum, hiz, dv_imu))
        saglam = bool(gecerli) and bool(np.isfinite(np.r_[t, konum, hiz, dv]).all())
        if not np.isfinite(dv).all():
            dv, self._imu_kayip = np.zeros(2), True
        self._tahmin[0] += self._tahmin[1] * DT + 0.5 * dv * DT
        self._tahmin[1] += dv

        surekli = saglam and bool(self.satir) and self.satir[-1][-1]
        if saglam:
            if self._son is not None and not surekli:
                self._bosluk_denetimi(t, konum, hiz)
                self._temiz = 0
            self._son = (t, konum, hiz)
            self._tahmin = np.zeros((2, 2))
            self._imu_kayip = False
            self._temiz += 1
        else:
            self._temiz = 0
            if self.satir:  # bozuk değer geçmişe karışmasın
                konum, hiz = np.array(self.satir[-1][1:3]), np.array(self.satir[-1][3:5])
            else:
                konum, hiz = np.zeros(2), np.zeros(2)
        self.satir.append((t, *konum, *hiz, *dv, surekli, saglam))

        self._olasi_kayma += max(0.0, np.hypot(*self._hiz_kaymasi) - HIZ_GURULTUSU) * DT
        if self._olasi_kayma > EN_BUYUK_SAPMA_M:
            self.onay_gerekli = True

        skor = self._skor()
        self.skorlar.append(skor)
        if dg.ilk_alarm(np.array(self.skorlar[-dg.ONAY_PENCERE :]), self.paket.karar.esik["hibrit"]) is not None:
            self._cal("GPS, IMU ile uyuşmuyor")
        if self.alarm:
            return ALARM
        if self.onay_gerekli or self._temiz < YENIDEN_DOGRULAMA_SN * HZ or not np.isfinite(skor):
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
