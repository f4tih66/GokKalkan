"""Yayınlanmış simülasyon verisinin denetimi.

Soru: yüksek puan saldırıyı tanımaktan mı, yoksa bölme hatasından ve kestirme yollardan mı geliyor?
Makaledeki gibi 0,5 saniyelik pencereler ve ham sensör özellikleri kullanılır.
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import veri_sim  # noqa: E402
from gokkalkan.ucus import hepsini_yukle  # noqa: E402

MUTLAK = ["latitude_deg", "longitude_deg", "altitude", "pressure_altitude"]


def pencerele(zip_yolu: Path, uye: str, grup: dict) -> pd.DataFrame:
    tip, sinif, dosya = uye.split("/")[-3:]
    kimlik = f"{tip}_{sinif}_{Path(dosya).stem[4:]}"
    df = veri_sim.tablo_oku(zip_yolu, uye)
    t = (df.pop("time_usec") - 0) / 1e6
    t = t - t.iloc[0]
    df["d_enlem"], df["d_boylam"] = df["latitude_deg"].diff(50), df["longitude_deg"].diff(50)
    g = df.groupby((t // 0.5).astype(int))
    x = g.mean()
    x["y"] = (x.pop("attack_enabled") >= 0.5).astype(int)
    x["sure"] = x.index * 0.5
    x["ucus"], x["grup"], x["tip"] = kimlik, grup[kimlik], tip
    return x.fillna(0).reset_index(drop=True)


def capraz(x: np.ndarray, y: np.ndarray, bolmeler) -> list[float]:
    puan = []
    for e, s in bolmeler:
        m = lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, verbose=-1, random_state=0)
        puan.append(roc_auc_score(y[s], m.fit(x[e], y[e]).predict_proba(x[s])[:, 1]))
    return puan


def main() -> None:
    zip_yolu = KOK / "data/raw/PX4_Simulation_Data.zip"
    grup = {u.kimlik: u.grup for u in hepsini_yukle(KOK / "data/interim/sim")}
    d = pd.concat(
        Parallel(8)(delayed(pencerele)(zip_yolu, u, grup) for u in veri_sim.uyeleri_listele(zip_yolu)),
        ignore_index=True,
    )
    y, g = d["y"].to_numpy(), d["grup"].to_numpy()
    ham = [c for c in d.columns if c not in ("y", "sure", "ucus", "grup", "tip")]
    goreli = [c for c in ham if c not in MUTLAK]
    rast = list(KFold(5, shuffle=True, random_state=0).split(d))
    plan = list(GroupKFold(5).split(d, y, g))
    deneyler = {
        "Ham sensörler, rastgele pencere bölme": (ham, rast),
        "Ham sensörler, plan bazlı bölme": (ham, plan),
        "Mutlak konum çıkarılmış, plan bazlı bölme": (goreli, plan),
        "Yalnızca uçuş süresi (saat), plan bazlı bölme": (["sure"], plan),
    }
    sonuc = {"pencere": len(d), "saldiri_orani": float(y.mean()), "deney": {}}
    for ad, (sut, bol) in deneyler.items():
        p = capraz(d[sut].to_numpy(), y, bol)
        sonuc["deney"][ad] = {"auroc": float(np.mean(p)), "std": float(np.std(p))}
        print(f"{ad:50s} {np.mean(p):.3f} ± {np.std(p):.3f}", flush=True)
    (KOK / "results").mkdir(exist_ok=True)
    (KOK / "results/veri_denetimi.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
