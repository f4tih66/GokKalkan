"""Kayıtlı bir uçuşu canlıymış gibi oynatır: python -m gokkalkan UCUS.npz --saldiri tutarli --hiz 1"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .paket import ALARM, Izleyici, yukle
from .saldiri import TURLER, rastgele, uygula
from .ucus import yukle as ucus_yukle


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="gokkalkan", description=__doc__)
    ap.add_argument("ucus", type=Path)
    ap.add_argument("--model", type=Path, default=Path("models"))
    ap.add_argument("--saldiri", choices=TURLER, help="verilmezse uçuş olduğu gibi izlenir")
    ap.add_argument("--hiz", type=float, default=1.0, help="kayma hızı [m/s]")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()

    izleyici = Izleyici(yukle(a.model))
    u = ucus_yukle(a.ucus)
    if a.saldiri:
        u = uygula(u, rastgele(u, np.random.default_rng(a.tohum), a.saldiri, a.hiz))
        print(f"{u.t[np.argmax(u.saldiri)]:6.1f} sn  saldırı başlıyor ({a.saldiri}, {a.hiz} m/s)")
    sure = []
    for k in range(len(u)):
        t0 = time.perf_counter()
        durum = izleyici.ekle(u.t[k], u.konum[k], u.hiz[k], u.dv_imu[k], k == 0 or k == 0 or bool(u.gecerli[k]))
        sure.append(time.perf_counter() - t0)
        if durum == ALARM:
            sapma = np.hypot(*u.kayma[k])
            print(f"{u.t[k]:6.1f} sn  ALARM: {izleyici.neden} (o ana kadarki sahte kayma {sapma:.1f} m)")
            break
    else:
        print(f"{u.t[-1]:6.1f} sn  uçuş bitti, alarm yok")
    print(f"adım başına işlem süresi: ortanca {np.median(sure) * 1e3:.1f} ms, en uzun {max(sure) * 1e3:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
