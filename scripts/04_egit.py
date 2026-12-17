"""Modelleri eğitir, eşikleri geliştirme parçasında seçer ve dondurur.

Kilitli test araçlarına burada hiç dokunulmaz (bkz. 05_test.py).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import degerlendir as dg  # noqa: E402
from gokkalkan.dl import DerinAg, Otokodlayici  # noqa: E402
from gokkalkan.fizik import FizikKurali  # noqa: E402
from gokkalkan.hibrit import Hibrit  # noqa: E402
from gokkalkan.ml import GradyanArtirma  # noqa: E402
from gokkalkan.ozellik import hedef  # noqa: E402
from gokkalkan.paket import Paket  # noqa: E402
from gokkalkan.saldiri import rastgele, uygula  # noqa: E402
from gokkalkan.ucus import hepsini_yukle  # noqa: E402

URETICILER = {"fizik": FizikKurali, "oto": Otokodlayici, "ml": GradyanArtirma, "dl": DerinAg}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kat", type=int, default=4)
    ap.add_argument("--hizli", action="store_true", help="kısa deneme; sonuçları raporlamayın")
    a = ap.parse_args()
    ucus = [u for u in hepsini_yukle(KOK / "data/interim/gercek") if not dg.kilitli_mi(u.grup)]
    grup = np.array([u.grup for u in ucus])
    rng = np.random.default_rng(7)
    saldirili = [[uygula(u, rastgele(u, rng)) for _ in range(4)] for u in ucus]
    print(len(ucus), "geliştirme uçuşu,", len(set(grup)), "araç", flush=True)

    ek = {"oto": {"adim": 200}, "dl": {"adim": 60}} if a.hizli else {}
    normal_s = {m: [None] * len(ucus) for m in URETICILER}
    saldiri_s = {m: [None] * len(ucus) for m in URETICILER}
    for kat, (e, s) in enumerate(GroupKFold(a.kat).split(ucus, groups=grup)):
        for m, uret in URETICILER.items():
            t0 = time.time()
            model = uret(**ek.get(m, {})).fit([ucus[i] for i in e])
            for i in s:
                normal_s[m][i] = model.skor(ucus[i])
                saldiri_s[m][i] = [model.skor(v) for v in saldirili[i]]
            print(f"kat {kat} {m:6s} {time.time() - t0:.0f} sn", flush=True)

    hibrit = Hibrit().fit(normal_s["ml"], normal_s["dl"])
    normal_s["hibrit"] = [hibrit.birlestir(x, y) for x, y in zip(normal_s["ml"], normal_s["dl"], strict=True)]
    saldiri_s["hibrit"] = [
        [hibrit.birlestir(x, y) for x, y in zip(p, q, strict=True)]
        for p, q in zip(saldiri_s["ml"], saldiri_s["dl"], strict=True)
    ]
    esik, rapor = {}, {}
    for m in normal_s:
        esik[m] = dg.esik_sec(normal_s[m])
        r = [
            dg.ucus_sonucu(v, s, esik[m])
            for i, v4 in enumerate(saldirili)
            for v, s in zip(v4, saldiri_s[m][i], strict=True)
        ]
        uclu = [(s, *hedef(v)) for i, v4 in enumerate(saldirili) for v, s in zip(v4, saldiri_s[m][i], strict=True)]
        uclu += [(s, *hedef(u)) for u, s in zip(ucus, normal_s[m], strict=True)]
        rapor[m] = {
            "adim_auroc": dg.adim_auroc(uclu),
            "tespit": float(np.mean([x["tespit"] for x in r])),
            "gecikme_ortanca_sn": float(np.nanmedian([x["gecikme_sn"] for x in r])),
            "kayma_ortanca_m": float(np.nanmedian([x["kayma_m"] for x in r])),
        }
        print(m, {k: round(v, 3) for k, v in rapor[m].items()}, flush=True)

    if a.hizli:
        return
    modeller = {m: uret().fit(ucus) for m, uret in URETICILER.items()}
    Paket(modeller, hibrit, esik).kaydet(KOK / "models")
    (KOK / "results/gelistirme.json").write_text(
        json.dumps({"ucus": len(ucus), "arac": len(set(grup)), "esik": esik, "capraz": rapor}, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
