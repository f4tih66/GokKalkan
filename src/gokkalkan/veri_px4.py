"""PX4 Flight Review'daki halka açık gerçek uçuş kayıtlarını seçer, indirir ve dönüştürür.

Kayıtlar CC-BY lisanslıdır. Mutlak konum ortak biçime yazılmaz.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .ucus import (
    BOSLUK_SN,
    DT,
    Ucus,
    en_buyuk_bosluk,
    enlem_boylam_metre,
    govdeden_dunyaya,
    kumulatif_integral,
    sutun_interp,
)

DIZIN_URL = "https://cdn.logs.px4.io/dbinfo.json"
GPS_GECIKME_SN = 0.11  # PX4 EKF2_GPS_DELAY varsayılanı
EN_KISA_SN, EN_UZUN_SN = 90.0, 300.0
KONULAR = [
    "vehicle_gps_position",
    "sensor_combined",
    "vehicle_attitude",
    "vehicle_land_detected",
]


def dizin_oku(yol: Path) -> list[dict]:
    ham = Path(yol).read_bytes()
    return json.loads(gzip.decompress(ham) if ham[:2] == b"\x1f\x8b" else ham)


def aday_sec(dizin: list[dict], n: int) -> list[dict]:
    """Gerçek quadrotor uçuşları, her araçtan en fazla bir tane.

    Önce pilotun olumlu puan verdikleri, sonra puansızlar gelir. Kaza ve "yetersiz" etiketliler alınmaz.
    """
    uygun = [
        k
        for k in dizin
        if k.get("mav_type") == "Quadrotor"
        and k.get("rating") in ("good", "great", "")
        and "SITL" not in (k.get("sys_hw") or "SITL")
        and 120 <= (k.get("duration_s") or 0) <= 900
        and k.get("vehicle_uuid")
        and not k.get("num_logged_errors")
    ]
    uygun.sort(key=lambda k: (k["rating"] == "", hashlib.sha256(k["log_id"].encode()).hexdigest()))
    gorulen, secilen = set(), []
    for k in uygun:
        if k["vehicle_uuid"] not in gorulen:
            gorulen.add(k["vehicle_uuid"])
            secilen.append(k)
        if len(secilen) == n:
            break
    return secilen


def _havada_aralik(veri: dict, t0: float, t1: float) -> tuple[float, float] | None:
    d = veri.get("vehicle_land_detected")
    if d is None:
        return None
    t = d["timestamp"] / 1e6
    yerde = d["landed"].astype(bool)
    kenar = np.append(t, t1)
    en_iyi, bas = None, None
    for i in range(len(t)):
        if not yerde[i] and bas is None:
            bas = max(kenar[i], t0)
        if bas is not None and (yerde[i] or i == len(t) - 1):
            son = kenar[i] if yerde[i] else t1
            if en_iyi is None or son - bas > en_iyi[1] - en_iyi[0]:
                en_iyi = (bas, son)
            bas = None
    return en_iyi


def donustur(ulg: Path, log_id: str, arac: str) -> Ucus | str:
    """ULog dosyasını Ucus'a çevirir. Uygun değilse nedenini metin olarak döndürür."""
    from pyulog import ULog

    u = ULog(str(ulg), KONULAR)
    veri = {}
    for d in u.data_list:
        if d.name not in veri or len(d.data["timestamp"]) > len(veri[d.name]["timestamp"]):
            veri[d.name] = d.data
    for konu in KONULAR:
        if konu not in veri:
            return f"konu yok: {konu}"

    g = veri["vehicle_gps_position"]
    if "latitude_deg" in g:
        enlem, boylam = g["latitude_deg"], g["longitude_deg"]
    else:
        enlem, boylam = g["lat"] * 1e-7, g["lon"] * 1e-7
    iyi = (g["fix_type"] >= 3) & (np.abs(enlem) > 1e-6) & (g["eph"] < 5.0)
    if iyi.sum() < 100:
        return "GPS kilidi yetersiz"
    tg = g["timestamp"][iyi] / 1e6 - GPS_GECIKME_SN
    tg, tekil = np.unique(tg, return_index=True)
    konum_ll = np.column_stack([enlem[iyi][tekil], boylam[iyi][tekil]])
    hiz = np.column_stack([g["vel_e_m_s"][iyi][tekil], g["vel_n_m_s"][iyi][tekil]]).astype(float)
    if np.median(np.diff(tg)) > 0.25:
        return "GPS 5 Hz'den yavaş"

    s, q = veri["sensor_combined"], veri["vehicle_attitude"]
    ti, si = np.unique(s["timestamp"] / 1e6, return_index=True)
    tq, qi = np.unique(q["timestamp"] / 1e6, return_index=True)
    if np.median(np.diff(ti)) > 0.03:
        return "IMU kaydı seyrek"
    ivme = np.column_stack([s[f"accelerometer_m_s2[{j}]"][si] for j in range(3)]).astype(float)
    kuat = np.column_stack([q[f"q[{j}]"][qi] for j in range(4)]).astype(float)
    isaret = np.sign(np.sum(kuat[1:] * kuat[:-1], axis=1))
    kuat[1:] *= np.cumprod(np.where(isaret == 0, 1, isaret))[:, None]

    aralik = _havada_aralik(veri, max(tg[0], ti[0], tq[0]), min(tg[-1], ti[-1], tq[-1]))
    if aralik is None:
        return "iniş bilgisi yok"
    # Kalkış ve iniş anlarındaki yer temasını dışarıda bırak
    bas, son = aralik[0] + 5.0, min(aralik[1] - 5.0, aralik[0] + 5.0 + EN_UZUN_SN)
    if son - bas < EN_KISA_SN:
        return "havada kalma kısa"

    ned = govdeden_dunyaya(sutun_interp(ti, tq, kuat), ivme)
    v_imu = kumulatif_integral(ti, ned[:, [1, 0]])  # NED -> doğu, kuzey
    t = np.arange(bas, son, DT)
    konum = sutun_interp(t, tg, enlem_boylam_metre(konum_ll[:, 0], konum_ll[:, 1]))
    hiz5 = sutun_interp(t, tg, hiz)
    if np.hypot(*hiz5.T).max() < 1.0:
        return "araç yatayda hareket etmemiş"
    dv = np.diff(sutun_interp(t, ti, v_imu), axis=0, prepend=0)
    dv[0] = 0
    gecerli = (
        (en_buyuk_bosluk(t, tg) <= BOSLUK_SN)
        & (en_buyuk_bosluk(t, ti) <= BOSLUK_SN)
        & (en_buyuk_bosluk(t, tq) <= BOSLUK_SN)
    )
    gecerli[0] = False
    if gecerli.mean() < 0.95:
        return "kayıtta çok boşluk var"
    n = len(t)
    return Ucus(
        kimlik=f"px4_{log_id}",
        grup="arac_" + hashlib.sha256(arac.encode()).hexdigest()[:10],
        kaynak="gercek",
        t=t - t[0],
        konum=konum - konum[0],
        hiz=hiz5,
        dv_imu=dv,
        gecerli=gecerli,
        saldiri=np.zeros(n, bool),
        kayma=np.zeros((n, 2)),
    )
