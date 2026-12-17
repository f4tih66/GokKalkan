"""Simülasyon verisini indirir (2,6 GB) ve ortak biçime çevirir."""

import sys
from collections import Counter
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import veri_sim  # noqa: E402

DRIVE_ID = "1jypbdKFP-4vN7HMwbnm4z4i-b0OhoPtS"


def main() -> None:
    zip_yolu = KOK / "data/raw/PX4_Simulation_Data.zip"
    if not zip_yolu.exists():
        import gdown

        zip_yolu.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=DRIVE_ID, output=str(zip_yolu), resume=True)
    cikti = KOK / "data/interim/sim"
    cikti.mkdir(parents=True, exist_ok=True)
    ucuslar = veri_sim.hepsini_donustur(zip_yolu)
    for u in ucuslar:
        u.kaydet(cikti)
    boyut = Counter(u.grup for u in ucuslar)
    print(len(ucuslar), "uçuş,", len(boyut), "plan; plan başına uçuş:", Counter(boyut.values()))


if __name__ == "__main__":
    main()
