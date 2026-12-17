import numpy as np
import pytest
import torch

from gokkalkan import degerlendir as dg
from gokkalkan import paket as pk
from gokkalkan import saldiri as sl
from gokkalkan import veri_px4, veri_sim
from gokkalkan.dl import TCN, DerinAg, Otokodlayici, kanallar
from gokkalkan.fizik import FizikKurali, artiklar, kayan_toplam, yon_duzeltmeli_artik
from gokkalkan.karar import KararKatmani
from gokkalkan.ml import GradyanArtirma
from gokkalkan.ozellik import ADLAR, KANAL_SUTUN, hedef, kanal_hedefi, ozellikler
from gokkalkan.ucus import DT, Ucus, en_buyuk_bosluk, enlem_boylam_metre, govdeden_dunyaya


def yapay(tohum: int = 0, n: int = 700, gurultu: float = 1.0) -> Ucus:
    """Kinematiği tutarlı, gürültülü bir uçuş."""
    rng = np.random.default_rng(tohum)
    t = np.arange(n) * DT
    faz = rng.uniform(0, 6)
    v = np.column_stack([4 * np.sin(0.1 * t + faz), 3 * np.cos(0.07 * t + faz)])
    konum = np.vstack([[0, 0], np.cumsum(0.5 * (v[1:] + v[:-1]) * DT, axis=0)])
    dv = np.diff(v, axis=0, prepend=v[:1])
    g = np.ones(n, bool)
    g[0] = False
    return Ucus(
        f"y{tohum}", f"arac_{tohum}", "yapay", t,
        konum + gurultu * 0.01 * rng.standard_normal((n, 2)),
        v + gurultu * 0.03 * rng.standard_normal((n, 2)),
        dv + gurultu * 0.02 * rng.standard_normal((n, 2)),
        g, np.zeros(n, bool), np.zeros((n, 2)),
    )  # fmt: skip


SALDIRI = dict(baslangic=50.0, hiz=2.0, rampa=3.0, hedef=30.0, yon=0.7)


@pytest.fixture(scope="module")
def paket():
    normal = [yapay(i) for i in range(6)]
    m = {
        "fizik": FizikKurali().fit(normal),
        "oto": Otokodlayici(adim=20).fit(normal),
        "ml": GradyanArtirma(kopya=2).fit(normal),
        "dl": DerinAg(adim=4, yigin=4).fit(normal),
    }
    return pk.Paket(m, KararKatmani().fit({k: [x.skor(u) for u in normal] for k, x in m.items()}))


# --- fizik ve saldırı ---


def test_gurultusuz_ucusta_artik_yok():
    for r in artiklar(yapay(gurultu=0)):
        assert np.abs(r).max() < 1e-9


def test_kuaterniyon_90_derece_sapma():
    q = np.array([[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]])
    np.testing.assert_allclose(govdeden_dunyaya(q, np.array([[1.0, 0, 0]])), [[0, 1, 0]], atol=1e-12)


def test_enlem_boylam_metre():
    m = enlem_boylam_metre(np.array([60.0, 60.001]), np.array([10.0, 10.001]))
    np.testing.assert_allclose(m[1], [55.6, 111.19], atol=0.05)


def test_konum_saldirisi_yalnizca_konum_hiz_artigini_bozar():
    u = yapay()
    v = sl.uygula(u, sl.Saldiri("konum", **SALDIRI))
    (a, b), (c, d) = artiklar(u), artiklar(v)
    np.testing.assert_allclose(d, b, atol=1e-9)
    np.testing.assert_allclose(np.hypot(*(c - a).sum(0)), 30, rtol=0.02)


def test_tutarli_saldiri_yalnizca_imu_artigini_bozar():
    u = yapay()
    v = sl.uygula(u, sl.Saldiri("tutarli", **SALDIRI))
    (a, b), (c, d) = artiklar(u), artiklar(v)
    np.testing.assert_allclose(c, a, atol=1e-9)
    assert np.hypot(*(d - b).cumsum(0).T).max() == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize("tur", sl.TURLER)
def test_saldiri_gps_konumunu_ve_gecmisi_degistirmez(tur):
    u = yapay()
    v = sl.uygula(u, sl.Saldiri(tur, **SALDIRI))
    np.testing.assert_array_equal(u.konum, v.konum)
    once = u.t < SALDIRI["baslangic"]
    np.testing.assert_array_equal(u.hiz[once], v.hiz[once])
    np.testing.assert_array_equal(u.dv_imu[once], v.dv_imu[once])
    assert not v.saldiri[once].any() and v.saldiri[~once].all()


@pytest.mark.parametrize("hiz,rampa,hedef_m", [(0.2, 15, 10), (5, 15, 10), (5, 0.2, 60), (1, 5, 30)])
def test_kayma_hedefe_ulasir(hiz, rampa, hedef_m):
    s = sl.Saldiri("konum", 5.0, hiz, rampa, hedef_m, 0.0)
    t = np.arange(0, 600, DT)
    v = sl.kayma_hizi(t, s)
    assert v.sum() * DT == pytest.approx(hedef_m, rel=0.05)
    assert v.max() <= hiz + 1e-9 and (v[t < 5] == 0).all()


def test_rastgele_saldiri_ucusa_sigar():
    u, rng = yapay(), np.random.default_rng(0)
    for _ in range(200):
        s = sl.rastgele(u, rng)
        assert sl.ISINMA_SN <= s.baslangic <= u.t[-1] - sl.KUYRUK_SN


def test_pusula_hatasi_ucus_sirasinda_duzeltilir():
    from dataclasses import replace

    u, a = yapay(n=1400), np.radians(40)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    bozuk = replace(u, dv_imu=u.dv_imu @ r.T)
    ham = np.hypot(*kayan_toplam(artiklar(bozuk)[1], 25)[900:].T).mean()
    duz = np.hypot(*kayan_toplam(yon_duzeltmeli_artik(bozuk)[0], 25)[900:].T).mean()
    assert duz < 0.35 * ham


def test_gurultu_kestirimi_ucus_basinda_sismez():
    """Saldırısız uçuşta oran özellikleri ilk saniyelerde de sonraki dakikalardaki gibi olmalı."""
    sut = [i for i, a in enumerate(ADLAR) if "_oran_" in a]
    x = np.stack([ozellikler(yapay(i, gurultu=3)) for i in range(12)])[:, :, sut]
    assert np.percentile(x[:, 10:150], 95) < 2 * np.percentile(x[:, 400:], 95) + 1


def test_konum_kanali_imu_ozelliklerini_gormez():
    assert not any(ADLAR[i].startswith(("hi", "imu")) for i in KANAL_SUTUN["konum"])


def test_egitim_saldirilari_erken_de_baslar():
    u, rng = yapay(), np.random.default_rng(0)
    b = np.array([sl.rastgele(u, rng, erken=sl.ERKEN_ORAN).baslangic for _ in range(400)])
    assert 0.25 < (b < sl.ISINMA_SN).mean() < 0.45 and b.min() < 3


# --- sızıntı ve kestirme yollar ---


def test_ozellikler_sure_ve_mutlak_konumdan_bagimsiz():
    from dataclasses import replace

    u = yapay()
    v = replace(u, t=u.t + 1000, konum=u.konum + [5e3, -2e3])
    np.testing.assert_allclose(ozellikler(u), ozellikler(v), atol=1e-4)
    np.testing.assert_allclose(kanallar(u), kanallar(v), atol=1e-4)


def test_ozellikler_yonden_bagimsiz():
    from dataclasses import replace

    u = yapay()
    r = np.array([[0.6, -0.8], [0.8, 0.6]])
    v = replace(u, konum=u.konum @ r.T, hiz=u.hiz @ r.T, dv_imu=u.dv_imu @ r.T)
    np.testing.assert_allclose(ozellikler(u), ozellikler(v), atol=1e-4)


def test_ozellik_adlari_sutunlarla_eslesir():
    assert ozellikler(yapay()).shape[1] == len(ADLAR) == len(set(ADLAR))


def test_kilitli_ayrim_kararli_ve_oranli():
    g = [f"arac_{i}" for i in range(4000)]
    k = [dg.kilitli_mi(x) for x in g]
    assert k == [dg.kilitli_mi(x) for x in g]
    assert 0.22 < np.mean(k) < 0.28


@pytest.mark.parametrize("model", ["fizik", "oto", "ml", "dl"])
def test_modeller_gelecege_bakmaz(paket, model):
    u = sl.uygula(yapay(9), sl.Saldiri("tutarli", **SALDIRI))
    tam = paket.modeller[model].skor(u)
    for n in (40, 300, 555):
        np.testing.assert_allclose(paket.modeller[model].skor(u.kes(n)), tam[:n], atol=1e-3)


def test_tcn_gradyani_gelecekten_gelmez():
    x = torch.randn(1, 12, 400, requires_grad=True)
    TCN().eval()(x)[0, :, 300].sum().backward()
    g = x.grad[0].abs().sum(0)
    assert g[301:].max() == 0 and g[300] > 0 and g[: 300 - 254].max() == 0


# --- etiket, alarm, eşik ---


def test_hedef_kayma_bitince_agirligi_sifirlar():
    v = sl.uygula(yapay(), sl.Saldiri("konum", **SALDIRI))
    y, w = hedef(v)
    assert w[v.t < 50].all() and not y[v.t < 50].any()
    assert y[(v.t > 55) & (v.t < 65)].all()
    assert not w[v.t > 50 + 30 / 2 + 3 + 11].any()


def test_tek_adimlik_sicrama_alarm_calmaz():
    s = np.zeros(50)
    s[20] = s[30] = 100
    assert dg.ilk_alarm(s, 1) is None
    s[40:44] = 100
    assert dg.ilk_alarm(s, 1) == 43


@pytest.mark.parametrize("n", [5, 19, 20, 100, 187])
def test_esik_yanlis_alarm_sinirini_tutar(n):
    rng = np.random.default_rng(n)
    s = [rng.standard_normal(200) for _ in range(n)]
    e = dg.esik_sec(s)
    assert np.mean([dg.ilk_alarm(x, e) is not None for x in s]) <= 0.05


def test_saldiridan_onceki_alarm_tespit_sayilmaz():
    v = sl.uygula(yapay(), sl.Saldiri("konum", **SALDIRI))
    s = np.zeros(len(v))
    s[100:110] = 9
    r = dg.ucus_sonucu(v, s, 1)
    assert r["erken"] and not r["tespit"]


# --- veri ---


def test_bosluk_artigi_sifirlanir():
    th = np.concatenate([np.arange(0, 10, 0.01), np.arange(15, 20, 0.01)])
    t = np.arange(0, 20, DT)
    b = en_buyuk_bosluk(t, th) > 1
    assert b[(t > 10.1) & (t < 15)].all() and not b[t < 9.9].any() and not b[t > 15.3].any()


def test_plan_gruplari_ayni_yolu_birlestirir():
    from dataclasses import replace

    a = replace(yapay(0), kimlik="Curved_Normal_1")
    b = replace(a, kimlik="Curved_Attacked_2", konum=a.konum + 1.0)
    c = replace(yapay(1), kimlik="Curved_Normal_3")
    c = replace(c, konum=c.konum + 500)
    g = veri_sim.plan_gruplari([a, b, c])
    assert g[0] == g[1] != g[2]


def test_aday_secimi_arac_basina_bir_ucus():
    k = dict(mav_type="Quadrotor", rating="good", sys_hw="PX4_FMU_V5", duration_s=200, num_logged_errors=0)
    d = [dict(k, log_id=str(i), vehicle_uuid=str(i % 3)) for i in range(9)]
    d += [dict(k, log_id="s", vehicle_uuid="s", sys_hw="PX4_SITL")]
    d += [dict(k, log_id="c", vehicle_uuid="c", rating="crash_pilot")]
    s = veri_px4.aday_sec(d, 10)
    assert sorted(x["vehicle_uuid"] for x in s) == ["0", "1", "2"]


def test_kayan_toplam():
    x = np.arange(1, 6, dtype=float)[:, None]
    np.testing.assert_array_equal(kayan_toplam(x, 3)[:, 0], [1, 3, 6, 9, 12])


# --- uçtan uca ---


def test_kaydet_yukle_ayni_skoru_verir(paket, tmp_path):
    paket.kaydet(tmp_path)
    yeni, u = pk.yukle(tmp_path), yapay(3)
    for m, s in paket.skorlar(u).items():
        np.testing.assert_allclose(yeni.skorlar(u)[m], s, atol=1e-5)
    assert yeni.karar.esik == paket.karar.esik


def test_canli_izleme_toplu_hesapla_ayni(paket):
    u = sl.uygula(yapay(4), sl.Saldiri("konum", **SALDIRI)).kes(320)
    iz = pk.Izleyici(paket)
    durum = [iz.ekle(u.t[k], u.konum[k], u.hiz[k], u.dv_imu[k], True) for k in range(len(u))]
    toplu = paket.skorlar(u)["hibrit"]
    np.testing.assert_allclose(iz.skorlar, toplu, atol=1e-3)
    ilk = dg.ilk_alarm(toplu, paket.karar.esik["hibrit"])
    assert (durum.index(pk.ALARM) if pk.ALARM in durum else None) == ilk


def _izle(paket, u, bozuk=(), kaydir=0.0, deger=None):
    """bozuk adımlarda GPS'i keser (ya da deger yazar), sonrasında konumu kaydırır."""
    iz = pk.Izleyici(paket)
    paket.karar.esik["hibrit"], eski = np.inf, paket.karar.esik["hibrit"]  # yalnızca boşluk denetimini sına
    durum = []
    for k in range(len(u)):
        konum = u.konum[k] + (kaydir if len(bozuk) and k > max(bozuk) else 0)
        if k in bozuk and deger is not None:
            konum = np.full(2, deger)
        durum.append(iz.ekle(u.t[k], konum, u.hiz[k], u.dv_imu[k], k not in bozuk or deger is not None))
    paket.karar.esik["hibrit"] = eski
    return durum


def test_bosluktan_sonra_kayan_konum_alarm_calar(paket):
    bozuk = range(150, 170)
    d = _izle(paket, yapay(5).kes(260), bozuk, kaydir=25.0)
    assert pk.ALARM not in d[:170] and d[170] == pk.ALARM and d[-1] == pk.ALARM


@pytest.mark.parametrize("deger", [None, np.nan, np.inf])
def test_bosluk_ve_bozuk_olcum_guvenli_sayilmaz(paket, deger):
    d = _izle(paket, yapay(5).kes(260), range(150, 170), deger=deger)
    assert d[149] == pk.GUVENLI
    assert set(d[150:215]) == {pk.DOGRULANAMIYOR}  # boşluk + 10 saniyelik yeniden doğrulama
    assert d[-1] == pk.GUVENLI


def test_sik_kisa_kesintilerle_azar_azar_kaydirma_yakalanir(paket):
    from dataclasses import replace

    u = yapay(6).kes(500)
    kesik, kayma = set(range(60, 500, 55)), np.zeros(len(u))
    for k in kesik:
        kayma[k + 1 :] += 1.3  # her biri tek başına sınırın altında
    d = _izle(paket, replace(u, konum=u.konum + kayma[:, None] * [1, 0]), kesik)
    assert pk.ALARM in d and d[110] != pk.ALARM


def test_tek_adimlik_kesinti_hizli_ucusta_yanlis_alarm_vermez(paket):
    from dataclasses import replace

    u = yapay(7).kes(300)
    v = np.array([20.0, 5.0])
    d = _izle(paket, replace(u, hiz=u.hiz + v, konum=u.konum + u.t[:, None] * v), {100, 180, 240})
    assert pk.ALARM not in d


def test_uzun_kesintiden_sonra_onay_gerekir(paket):
    iz, u = pk.Izleyici(paket), yapay(8).kes(400)
    iz._skor = lambda: 0.0
    d = []
    for k in range(400):
        if k == 300:
            iz.konumu_onayla()
        d.append(iz.ekle(u.t[k], u.konum[k], u.hiz[k], u.dv_imu[k], not 100 <= k < 130))
    assert set(d[100:300]) == {pk.DOGRULANAMIYOR} and d[-1] == pk.GUVENLI


def test_kesintide_sokulan_hiz_kaymasi_birikince_yakalanir(paket):
    from dataclasses import replace

    u, ek = yapay(6).kes(500), np.zeros(500)
    kesik = set(range(60, 500, 60))
    for k in kesik:
        ek[k + 1 :] += 0.8  # her biri tek başına sınırın altında; konum da hızla tutarlı kayıyor
    kayma = np.column_stack([np.cumsum(ek) * DT, np.zeros(500)])
    v = replace(u, hiz=u.hiz + ek[:, None] * [1, 0], konum=u.konum + kayma)
    assert pk.ALARM in _izle(paket, v, kesik)


def test_uzun_kesintiden_sonra_buyuk_sicrama_alarm_calar(paket):
    d = _izle(paket, yapay(5).kes(260), range(150, 190), kaydir=60.0)
    assert d[189] == pk.DOGRULANAMIYOR and d[190] == pk.ALARM


@pytest.mark.parametrize("kesinti", [3, 40])
def test_kesintide_kabul_edilen_hiz_farki_guvenli_kalamaz(paket, kesinti):
    from dataclasses import replace

    u, ek = yapay(6).kes(600), np.zeros(600)
    ek[100 + kesinti :] = 0.95  # tek kesintide sokulan, tek başına alarm sınırının altında kalan hız
    kayma = np.column_stack([np.cumsum(ek) * DT, np.zeros(600)])
    v = replace(u, hiz=u.hiz + ek[:, None] * [1, 0], konum=u.konum + kayma)
    iz, d = pk.Izleyici(paket), []
    iz._skor = lambda: 0.0
    for k in range(600):
        if k == 200:
            iz.konumu_onayla()
        d.append(iz.ekle(v.t[k], v.konum[k], v.hiz[k], v.dv_imu[k], not 100 <= k < 100 + kesinti))
    assert d[-1] != pk.GUVENLI


def test_imu_da_yoksa_onay_istenir_imkansiz_hareket_alarmdir(paket):
    for sure, sicrama, beklenen in (
        (1, 1.0, pk.DOGRULANAMIYOR),
        (4, 5.0, pk.DOGRULANAMIYOR),
        (10, 80.0, pk.ALARM),
    ):
        iz, u = pk.Izleyici(paket), yapay(5).kes(260)
        iz._skor = lambda: 0.0
        for k in range(260):
            kesik = 150 <= k < 150 + sure
            konum = u.konum[k] + (sicrama if k >= 150 + sure else 0)
            d = iz.ekle(u.t[k], konum, u.hiz[k], [np.nan] * 2 if kesik else u.dv_imu[k], not kesik)
        assert d == beklenen
        if d == pk.DOGRULANAMIYOR:
            iz.konumu_onayla()
            v = yapay(5).kes(400)
            for k in range(260, 400):
                d = iz.ekle(v.t[k], v.konum[k] + sicrama, v.hiz[k], v.dv_imu[k], True)
            assert d == pk.GUVENLI


def test_hesaplanamayan_skor_guvenli_sayilmaz(paket, monkeypatch):
    monkeypatch.setattr(pk.Izleyici, "_skor", lambda self: float("nan"))
    assert pk.GUVENLI not in _izle(paket, yapay(5).kes(120))


def test_kanal_hedefi_turleri_ayirir():
    v = sl.uygula(yapay(), sl.Saldiri("tutarli", **SALDIRI))
    y, w = kanal_hedefi(v, "tutarli")
    assert y[:, 1].any() and not y[:, 0].any() and not w[v.saldiri, 0].any()


def test_kanallar_kendi_butcesiyle_olceklenir(paket):
    """Bir kanalın çok büyük değerleri diğer kanalın eşiğini yükseltmemeli."""
    rng = np.random.default_rng(0)
    ham = [np.abs(rng.standard_normal((300, 2))) * [1, 1000] for _ in range(100)]
    k = KararKatmani().fit({"ml": ham, "dl": ham})
    s = k({"ml": np.tile([20.0, 0.0], (10, 1))})["ml"].max(axis=1)
    assert dg.ilk_alarm(s, k.esik["ml"]) is not None
