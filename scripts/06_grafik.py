"""results/ altındaki JSON'lardan README grafiklerini üretir."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from gokkalkan import degerlendir as dg  # noqa: E402
from gokkalkan.paket import yukle  # noqa: E402
from gokkalkan.saldiri import Saldiri, uygula  # noqa: E402
from gokkalkan.ucus import yukle as ucus_yukle  # noqa: E402

METIN, IKINCIL, IZGARA = "#191919", "#666666", "#e6e6e6"
RENK = {"ml": "#257de0", "dl": "#f47230", "fizik": "#00b894", "hibrit": "#6a4ce2"}
AD = {"fizik": "Fizik kuralı", "ml": "ML (LightGBM)", "dl": "DL (TCN)", "hibrit": "Hibrit"}
ISARET = {"fizik": "s", "ml": "o", "dl": "^", "hibrit": "D"}
plt.rcParams.update({
    "font.size": 10, "text.color": METIN, "axes.labelcolor": IKINCIL, "axes.edgecolor": IZGARA,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlelocation": "left", "figure.facecolor": "white", "svg.hashsalt": "g",
})  # fmt: skip


def denetim(cikti: Path) -> None:
    d = json.loads((KOK / "results/veri_denetimi.json").read_text(encoding="utf-8"))["deney"]
    adlar, deger = list(d), [x["auroc"] for x in d.values()]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    y = np.arange(len(adlar))[::-1]
    ax.barh(y, np.array(deger) - 0.5, left=0.5, height=0.55, color=RENK["ml"])
    for yi, v in zip(y, deger, strict=True):
        ax.text(v + 0.006, yi, f"{v:.3f}".replace(".", ","), va="center")
    ax.set_yticks(y, adlar)
    ax.tick_params(axis="y", labelcolor=METIN, length=0)
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUROC (0,5 = yazı tura)")
    ax.set_title("Yayınlanan veride aynı model, farklı sınav")
    fig.savefig(cikti / "veri_denetimi.png", dpi=160, bbox_inches="tight")


def hiz_egrisi(cikti: Path) -> None:
    g = json.loads((KOK / "results/test.json").read_text(encoding="utf-8"))["gercek"]
    fig, eks = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    basliklar = {"konum": "Yalnızca konum sahte", "tutarli": "Konum ve hız birlikte sahte"}
    for ax, (tur, baslik) in zip(eks, basliklar.items(), strict=True):
        for m in RENK:
            h = g[m]["tur_hiz"][tur]
            x = [float(k) for k in h]
            ax.plot(x, [100 * v["tespit"] for v in h.values()], color=RENK[m], lw=2, marker=ISARET[m], ms=7,
                    mec="white", mew=1.2, label=AD[m])  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0,25", "0,5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_ylim(-3, 103)
        ax.set_title(baslik)
        ax.set_xlabel("Kayma hızı (m/s)")
    eks[0].set_ylabel("Yakalanan saldırı (%)")
    fig.legend(*eks[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.09))  # fmt: skip
    fig.savefig(cikti / "kayma_hizi.png", dpi=160, bbox_inches="tight")


def ornek_ucus(cikti: Path) -> None:
    p = yukle(KOK / "models")
    u = ucus_yukle(sorted((KOK / "ornek").glob("*.npz"))[0])
    v = uygula(u, Saldiri("tutarli", 90.0, 4.0, 8.0, 45.0, 0.6))
    s, esik = p.skorlar(v)["hibrit"], p.karar.esik["hibrit"]
    k = dg.ilk_alarm(s, esik)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    a.plot(v.t, np.hypot(*v.kayma.T), color=RENK["dl"], lw=2)
    a.set_ylabel("Sahte kayma (m)")
    a.set_title("Örnek: gerçek uçuş kaydına eklenmiş, hızı da sahteleyen saldırı (4 m/s)")
    b.plot(v.t, s, color=RENK["hibrit"], lw=1.5)
    b.axhline(esik, color=IKINCIL, lw=1, ls="--")
    b.text(v.t[-1], esik, " eşik", va="center", color=IKINCIL)
    b.set_ylabel("Hibrit skor")
    b.set_xlabel("Uçuş süresi (sn)")
    for ax in (a, b):
        ax.axvline(90, color=IKINCIL, lw=1)
        if k is not None:
            ax.axvline(v.t[k], color="#c62828", lw=1.5)
    a.text(89, a.get_ylim()[1] * 0.9, "saldırı", ha="right", color=IKINCIL)
    if k is not None:
        a.text(v.t[k] + 1, a.get_ylim()[1] * 0.9, f"alarm (+{v.t[k] - 90:.1f} sn)".replace(".", ","), color=METIN)
    fig.savefig(cikti / "ornek_ucus.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    hedef = KOK / "docs/img"
    hedef.mkdir(parents=True, exist_ok=True)
    denetim(hedef)
    hiz_egrisi(hedef)
    ornek_ucus(hedef)
