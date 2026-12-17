"""Gerçek PX4 uçuşlarını indirir, ortak biçime çevirir. Ham kayıt dönüştürülünce silinir."""

import argparse
import json
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import requests

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import veri_px4  # noqa: E402

KAYIT_URL = "https://cdn.logs.px4.io/{}.ulg"
EN_BUYUK_BAYT = 40_000_000


def isle(kayit: dict, ham: Path, cikti: Path) -> tuple[str, str]:
    try:  # dizin dışarıdan gelir: yalnızca geçerli UUID dosya adına ve adrese girebilir
        kimlik = str(uuid.UUID(kayit["log_id"]))
    except (ValueError, TypeError, AttributeError):
        return repr(kayit.get("log_id")), "geçersiz kimlik"
    if (cikti / f"px4_{kimlik}.npz").exists():
        return kimlik, "tamam"
    yol = ham / f"{kimlik}.ulg"
    try:
        with requests.get(KAYIT_URL.format(kimlik), stream=True, timeout=60, allow_redirects=False) as r:
            r.raise_for_status()
            if r.status_code != 200:
                return kimlik, f"hata: HTTP {r.status_code}"
            if int(r.headers.get("Content-Length", 0)) > EN_BUYUK_BAYT:
                return kimlik, "dosya büyük"
            toplam = 0
            with open(yol, "wb") as f:
                for parca in r.iter_content(1 << 20):
                    toplam += len(parca)
                    if toplam > EN_BUYUK_BAYT:
                        return kimlik, "dosya büyük"
                    f.write(parca)
        sonuc = veri_px4.donustur(yol, kimlik, kayit["vehicle_uuid"])
        if isinstance(sonuc, str):
            return kimlik, sonuc
        sonuc.kaydet(cikti)
        return kimlik, "tamam"
    except Exception as e:  # tek bozuk kayıt bütün indirmeyi durdurmasın
        return kimlik, f"hata: {type(e).__name__}"
    finally:
        yol.unlink(missing_ok=True)


def yaz(liste: Path, durum: dict) -> None:
    liste.write_text(json.dumps(dict(sorted(durum.items())), ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aday", type=int, default=700, help="denenecek kayıt sayısı")
    ap.add_argument("--isci", type=int, default=8)
    a = ap.parse_args()
    ham, cikti = KOK / "data/px4", KOK / "data/interim/gercek"
    ham.mkdir(parents=True, exist_ok=True)
    cikti.mkdir(parents=True, exist_ok=True)
    dizin = ham / "dbinfo.json"
    if not dizin.exists():
        r = requests.get(veri_px4.DIZIN_URL, timeout=180)
        r.raise_for_status()
        dizin.write_bytes(r.content)
    adaylar = veri_px4.aday_sec(veri_px4.dizin_oku(dizin), a.aday)
    print(len(adaylar), "aday", flush=True)
    liste = KOK / "data/gercek_ucus_listesi.json"
    durum = json.loads(liste.read_text(encoding="utf-8")) if liste.exists() else {}
    durum = {k: s for k, s in durum.items() if not s.startswith("hata")}
    adaylar = [k for k in adaylar if k["log_id"] not in durum]
    with ProcessPoolExecutor(a.isci) as h:
        for i, g in enumerate(as_completed([h.submit(isle, k, ham, cikti) for k in adaylar]), 1):
            kimlik, sonuc = g.result()
            durum[kimlik] = sonuc
            if i % 25 == 0:
                print(i, sum(s == "tamam" for s in durum.values()), "uygun", flush=True)
                yaz(liste, durum)
    yaz(liste, durum)


if __name__ == "__main__":
    main()
