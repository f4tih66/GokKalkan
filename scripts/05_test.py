"""Dondurulmuş modelleri iki sınavdan geçirir.

A) Kilitli test: eğitimde hiç görülmemiş araçların gerçek uçuşları + eklenen saldırılar.
B) Dış test: başka bir ekibin simülasyonda, kapalı çevrimde uyguladığı orijinal saldırılar.
   Planların "tani" yarısı ilk sürümün hatasını bulmakta kullanıldı; sonuç olarak "son" yarısı okunur.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import degerlendir as dg  # noqa: E402
from gokkalkan.ozellik import hedef  # noqa: E402
from gokkalkan.paket import SIRA, yukle  # noqa: E402
from gokkalkan.saldiri import TURLER, rastgele, uygula  # noqa: E402
from gokkalkan.ucus import hepsini_yukle  # noqa: E402

HIZLAR = (0.25, 0.5, 1.0, 2.0, 4.0)
TEKRAR = 2
TIPLER = ("Straight", "Curved", "Random")


def ozet(satirlar: list[dict], rng) -> dict:
    t = np.array([s["tespit"] for s in satirlar], float)
    g = np.array([s["grup"] for s in satirlar])
    bul = [s for s in satirlar if s["tespit"]]
    return {
        "n": len(t),
        "tespit": float(t.mean()),
        "ga95": dg.guven_araligi(t, g, rng),
        "erken": float(np.mean([s["erken"] for s in satirlar])),
        "gecikme_ortanca_sn": float(np.median([s["gecikme_sn"] for s in bul])) if bul else None,
        "gecikme_p90_sn": float(np.percentile([s["gecikme_sn"] for s in bul], 90)) if bul else None,
        "kayma_ortanca_m": float(np.median([s["kayma_m"] for s in bul])) if bul else None,
    }


def yanlis_alarm(ucuslar, skorlar, esik, rng) -> dict:
    a = np.array([dg.ilk_alarm(s, esik) is not None for s in skorlar], float)
    saat = sum(u.t[-1] for u in ucuslar) / 3600
    return {
        "ucus": len(a),
        "oran": float(a.mean()),
        "ga95": dg.guven_araligi(a, np.array([u.grup for u in ucuslar]), rng),
        "saat": saat,
        "alarm_saat": float(a.sum() / saat),
    }


def main() -> None:
    rng = np.random.default_rng(2026)
    paket = yukle(KOK / "models")
    gercek = [u for u in hepsini_yukle(KOK / "data/interim/gercek") if dg.kilitli_mi(u.grup)]
    sim = hepsini_yukle(KOK / "data/interim/sim")
    sonuc = {"gercek": {"arac": len({u.grup for u in gercek})}, "sim": {}}

    normal = [paket.skorlar(u) for u in gercek]
    satir, uclu = defaultdict(list), defaultdict(list)
    for u in gercek:
        for tur in TURLER:
            for hiz in HIZLAR:
                for _ in range(TEKRAR):
                    v = uygula(u, rastgele(u, rng, tur, hiz))
                    for m, s in paket.skorlar(v).items():
                        satir[m, tur, hiz].append({"grup": u.grup, **dg.ucus_sonucu(v, s, paket.karar.esik[m])})
                        uclu[m, tur].append((s, *hedef(v)))
    for m in SIRA:
        temiz = [(s[m], *hedef(u)) for u, s in zip(gercek, normal, strict=True)]
        sonuc["gercek"][m] = {
            "yanlis_alarm": yanlis_alarm(gercek, [s[m] for s in normal], paket.karar.esik[m], rng),
            "adim_auroc": {t: dg.adim_auroc(uclu[m, t] + temiz) for t in TURLER},
            "tur": {t: ozet(sum((satir[m, t, h] for h in HIZLAR), []), rng) for t in TURLER},
            "tur_hiz": {t: {str(h): ozet(satir[m, t, h], rng) for h in HIZLAR} for t in TURLER},
        }

    sim_s = [paket.skorlar(u) for u in sim]
    for m in SIRA:
        bolum = {}
        for yari, tip in [("son", t) for t in TIPLER] + [("tani", "")]:
            cift = [
                (u, s[m])
                for u, s in zip(sim, sim_s, strict=True)
                if dg.tani_mi(u.grup) == (yari == "tani") and u.kimlik.startswith(tip)
            ]
            nor = [(u, s) for u, s in cift if not u.saldiri.any()]
            sal = [(u, s) for u, s in cift if u.saldiri.any()]
            satirlar = [{"grup": u.grup, **dg.ucus_sonucu(u, s, paket.karar.esik[m])} for u, s in sal]
            bolum[f"{yari} {tip}".strip()] = {
                "tespit": ozet(satirlar, rng),
                "yanlis_alarm": yanlis_alarm([u for u, _ in nor], [s for _, s in nor], paket.karar.esik[m], rng),
            }
        sonuc["sim"][m] = bolum

    (KOK / "results/test.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")
    for m in SIRA:
        g = sonuc["gercek"][m]
        print(f"\n{m}: yanlış alarm {g['yanlis_alarm']['oran']:.1%} ({g['yanlis_alarm']['alarm_saat']:.2f}/saat)")
        for t in TURLER:
            hizlar = " ".join(f"{h}:{g['tur_hiz'][t][str(h)]['tespit']:.2f}" for h in HIZLAR)
            print(f"  {t:8s} AUROC {g['adim_auroc'][t]:.3f} tespit {g['tur'][t]['tespit']:.2f} | {hizlar}")
        for tip, b in sonuc["sim"][m].items():
            print(
                f"  sim {tip:12s} tespit {b['tespit']['tespit']:.2f} erken {b['tespit']['erken']:.2f} "
                f"gecikme {b['tespit']['gecikme_ortanca_sn']} yanlış alarm {b['yanlis_alarm']['oran']:.2f}"
            )


if __name__ == "__main__":
    main()
