"""Kesinti kuralının gerçek uçuşlardaki yanlış alarmı (yalnızca geliştirme uçuşları).

1) Kayıtlardaki doğal boşluklar (IMU da eksik sayılır).
2) Boşluksuz uçuşlarda yapay GPS kesintileri: IMU sağlam, saldırı yok.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import degerlendir as dg  # noqa: E402
from gokkalkan import paket as pk  # noqa: E402
from gokkalkan.ucus import DT, hepsini_yukle  # noqa: E402


def izle(u, kesik: np.ndarray, imu_var: bool) -> str:
    iz = pk.Izleyici(None)
    iz.paket = type("P", (), {"karar": type("K", (), {"esik": {"hibrit": np.inf}})})
    iz._skor = lambda: 0.0  # yalnızca kesinti kuralı sınanır
    for k in range(len(u)):
        dv = u.dv_imu[k] if imu_var or not kesik[k] else [np.nan] * 2
        durum = iz.ekle(u.t[k], u.konum[k], u.hiz[k], dv, not kesik[k])
    return durum


def main() -> None:
    ucus = [u for u in hepsini_yukle(KOK / "data/interim/gercek") if not dg.kilitli_mi(u.grup)]
    rng, sonuc = np.random.default_rng(3), {}
    bosluklu = [u for u in ucus if (~u.gecerli[1:]).any()]
    d = Counter(izle(u, np.r_[False, ~u.gecerli[1:]], False) for u in bosluklu)
    sonuc["dogal_bosluk"] = {"ucus": len(bosluklu), **d}
    temiz = [u for u in ucus if u.gecerli[1:].all()]
    for sure in (0.2, 1.0, 3.0):
        d = Counter()
        for u in temiz:
            kesik = np.zeros(len(u), bool)
            for b in rng.choice(np.arange(60, len(u) - 120, 60), 3, replace=False):
                kesik[b : b + round(sure / DT)] = True
            d[izle(u, kesik, True)] += 1
        sonuc[f"yapay_3x{sure}sn"] = {"ucus": len(temiz), **d}
    for k, v in sonuc.items():
        print(k, v)
    yol = KOK / "results/kesinti.json"
    yol.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
