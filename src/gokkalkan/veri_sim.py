"""Finn ve ark. (2024) PX4/Gazebo gizli GPS aldatma verisini ortak biçime çevirir.

Aynı uçuş planının normal ve saldırılı uçuşları dosya adlarından anlaşılmıyor. Planlar, yolların
geometrik benzerliğinden bulunur ve bölme birimi olarak kullanılır.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .ucus import (
    BOSLUK_SN,
    DT,
    YERCEKIMI,
    Ucus,
    en_buyuk_bosluk,
    enlem_boylam_metre,
    govdeden_dunyaya,
    kumulatif_integral,
    sutun_interp,
)

PLAN_ESIK_M = 10.0  # iki yolun ortalama uzaklığı bundan küçükse aynı plan sayılır


def uyeleri_listele(zip_yolu: Path) -> list[str]:
    with zipfile.ZipFile(zip_yolu) as z:
        return sorted(n for n in z.namelist() if "/Merged/" in n and n.endswith(".csv"))


def tablo_oku(zip_yolu: Path, uye: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_yolu) as z:
        df = pd.read_csv(io.BytesIO(z.read(uye)))
    return df.drop_duplicates("time_usec").sort_values("time_usec").reset_index(drop=True)


def donustur(df: pd.DataFrame, kimlik: str) -> Ucus:
    th = (df["time_usec"].to_numpy() - df["time_usec"].iloc[0]) / 1e6
    q = df[["orientation_w", "orientation_x", "orientation_y", "orientation_z"]].to_numpy()
    ivme = df[[f"linear_acceleration_{e}" for e in "xyz"]].to_numpy()
    dunya = govdeden_dunyaya(q, ivme)  # Gazebo: x doğu, y kuzey, z yukarı
    dunya[:, 2] -= YERCEKIMI
    v_imu = kumulatif_integral(th, dunya[:, :2])
    konum = enlem_boylam_metre(df["latitude_deg"].to_numpy(), df["longitude_deg"].to_numpy())
    hiz = df[["velocity_east", "velocity_north"]].to_numpy()
    t = np.arange(0, th[-1], DT)
    dv = np.diff(sutun_interp(t, th, v_imu), axis=0, prepend=0)
    dv[0] = 0
    gecerli = en_buyuk_bosluk(t, th) <= BOSLUK_SN
    gecerli[0] = False
    etiket = df["attack_enabled"].to_numpy() > 0.5
    return Ucus(
        kimlik=kimlik,
        grup="",
        kaynak="sim",
        t=t,
        konum=sutun_interp(t, th, konum),
        hiz=sutun_interp(t, th, hiz),
        dv_imu=dv,
        gecerli=gecerli,
        saldiri=etiket[np.searchsorted(th, t).clip(0, len(th) - 1)],
        kayma=np.zeros((len(t), 2)),
    )


def yol_uzakligi(a: np.ndarray, b: np.ndarray) -> float:
    """Kısa yolun noktalarından uzun yola ortalama en yakın uzaklık [m]."""
    return min(float(np.mean(cKDTree(b).query(a)[0])), float(np.mean(cKDTree(a).query(b)[0])))


def plan_gruplari(ucuslar: list[Ucus], esik: float = PLAN_ESIK_M) -> np.ndarray:
    n = len(ucuslar)
    tip = [u.kimlik.split("_")[0] for u in ucuslar]
    i, j = np.triu_indices(n, 1)
    ayni = np.array([tip[a] == tip[b] for a, b in zip(i, j, strict=True)])
    i, j = i[ayni], j[ayni]
    d = np.array([yol_uzakligi(ucuslar[a].konum, ucuslar[b].konum) for a, b in zip(i, j, strict=True)])
    m = d < esik
    return connected_components(coo_matrix((np.ones(m.sum()), (i[m], j[m])), (n, n)), directed=False)[1]


def hepsini_donustur(zip_yolu: Path, isci: int = 8) -> list[Ucus]:
    def bir(uye: str) -> Ucus:
        tip, sinif, dosya = uye.split("/")[-3:]
        return donustur(tablo_oku(zip_yolu, uye), f"{tip}_{sinif}_{Path(dosya).stem[4:]}")

    ucuslar = Parallel(isci)(delayed(bir)(u) for u in uyeleri_listele(zip_yolu))
    grup = plan_gruplari(ucuslar)

    return [replace(u, grup=f"plan_{g:03d}") for u, g in zip(ucuslar, grup, strict=True)]
