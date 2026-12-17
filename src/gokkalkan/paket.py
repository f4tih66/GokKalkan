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
from .fizik import FizikKurali
from .hibrit import Hibrit
from .ml import GradyanArtirma
from .ucus import Ucus

SIRA = ("fizik", "oto", "ml", "dl", "hibrit")


@dataclass
class Paket:
    modeller: dict
    hibrit: Hibrit
    esik: dict

    def skorlar(self, u: Ucus) -> dict[str, np.ndarray]:
        s = {m: model.skor(u) for m, model in self.modeller.items()}
        s["hibrit"] = self.hibrit.birlestir(s["ml"], s["dl"])
        return s

    def hibrit_skor(self, u: Ucus) -> np.ndarray:
        return self.hibrit.birlestir(self.modeller["ml"].skor(u), self.modeller["dl"].skor(u))

    def kaydet(self, klasor: Path) -> None:
        klasor = Path(klasor)
        klasor.mkdir(parents=True, exist_ok=True)
        m = self.modeller
        # Booster.save_model Windows'ta ASCII dışı yollarda sorun çıkarabildiği için metin olarak yazılır
        (klasor / "ml.txt").write_text(m["ml"].booster.model_to_string(), encoding="utf-8", newline="\n")
        torch.save(m["dl"].ag_.state_dict(), klasor / "dl.pt")
        torch.save(m["oto"].ag_.state_dict(), klasor / "oto.pt")
        ayar = {"esik": self.esik, "hibrit": self.hibrit.ayar_, "fizik_olcek": m["fizik"].olcek_.tolist()}
        (klasor / "ayar.json").write_text(json.dumps(ayar, indent=1), encoding="utf-8")


def yukle(klasor: Path) -> Paket:
    klasor = Path(klasor)
    ayar = json.loads((klasor / "ayar.json").read_text(encoding="utf-8"))
    fizik, ml, dl, oto, hibrit = FizikKurali(), GradyanArtirma(), DerinAg(), Otokodlayici(), Hibrit()
    fizik.olcek_ = np.array(ayar["fizik_olcek"])
    ml.booster = lgb.Booster(model_str=(klasor / "ml.txt").read_text(encoding="utf-8"))
    dl.ag_, oto.ag_ = TCN().to(AYGIT), Otokodlayici.ag_kur()
    for model, ad in ((dl, "dl"), (oto, "oto")):
        model.ag_.load_state_dict(torch.load(klasor / f"{ad}.pt", map_location=AYGIT, weights_only=True))
        model.ag_.eval()
    hibrit.ayar_ = [tuple(p) for p in ayar["hibrit"]]
    return Paket({"fizik": fizik, "oto": oto, "ml": ml, "dl": dl}, hibrit, ayar["esik"])


class Izleyici:
    """Uçuş sırasında her 0,2 saniyede bir çağrılır; alarm çalınca açık kalır."""

    def __init__(self, paket: Paket):
        self.paket = paket
        self.satir: list[tuple] = []
        self.skorlar: list[float] = []
        self.alarm = False

    def ekle(self, t: float, konum, hiz, dv_imu, gecerli: bool) -> bool:
        self.satir.append((t, *konum, *hiz, *dv_imu, gecerli))
        x = np.array(self.satir, dtype=float)
        n = len(x)
        u = Ucus("canli", "", "canli", x[:, 0], x[:, 1:3], x[:, 3:5], x[:, 5:7], x[:, 7] > 0.5,
                 np.zeros(n, bool), np.zeros((n, 2)))  # fmt: skip
        self.skorlar.append(float(self.paket.hibrit_skor(u)[-1]))
        if dg.ilk_alarm(np.array(self.skorlar[-dg.ONAY_PENCERE :]), self.paket.esik["hibrit"]) is not None:
            self.alarm = True
        return self.alarm
