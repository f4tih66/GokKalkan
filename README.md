# GökKalkan

İHA'larda **gizli GPS aldatma** (spoofing) saldırısını uçuş sırasında tespit eden sistem. Fizik kuralı, makine
öğrenmesi ve derin öğrenmeyi aynı sınavda karşılaştırır. Eğitim ve test, 349 farklı drone'un gerçek uçuş
kaydıyla yapıldı.

## Problem

Sivil GPS sinyali şifresizdir ve taklit edilebilir. Dikkatli bir saldırgan konumu sıçratmaz, her ölçümde birkaç
santimetre kaydırır. Uçuş kontrolcüsü bunu normal sayar: ekranda drone rotasındadır, gerçekte başka yere gider.

GökKalkan, saldırganın uzaktan değiştiremediği bir tanık kullanır: drone'un kendi ivmeölçeri (IMU). Üç soru sorar:

1. GPS konumundaki değişim, GPS'in söylediği hızla uyuşuyor mu?
2. GPS hızındaki değişim, IMU'nun hissettiği ivmeyle uyuşuyor mu?
3. Uyuşmazlık, bu drone'un olağan gürültüsünden büyük mü?

```mermaid
flowchart LR
  G["GPS konumu ve hızı"] --> F["Fizik katmanı<br/>uyuşmazlık sinyalleri"]
  I["IMU ve yönelim"] --> F
  F --> M["ML<br/>LightGBM"]
  F --> D["DL<br/>nedensel TCN"]
  M --> K["Karar katmanı<br/>saldırı türü başına eşik"]
  D --> K
  G --> B["Kesinti denetimi"]
  K --> S["güvenli / doğrulanamıyor / ALARM"]
  B --> S
```

## Sonuçlar

**Kilitli test.** Eğitimde hiç görülmemiş 108 drone'un gerçek uçuşu; her birine 20 saldırı eklendi. Köşeli
parantezler, drone bazında yeniden örneklemeyle hesaplanan %95 güven aralığıdır.

| Yöntem | Yalnızca konum sahte | Konum ve hız birlikte sahte | Yanlış alarm veren uçuş |
|---|---|---|---|
| Fizik kuralı (öğrenmesiz) | %40 [39-41] | %1 [0-3] | %2,8 [0-6,5] |
| Otokodlayıcı (denetimsiz DL) | %28 [27-30] | %0 | %0,9 [0-2,8] |
| ML (LightGBM) | %97 [95-99] | %19 [16-22] | %2,8 [0-6,5] |
| DL (TCN) | %97 [95-99] | %1 [0-3] | %2,8 [0-6,5] |
| **Hibrit** | **%98 [97-99]** | %18 [15-22] | **%0,9 [0-3,7]** |

Hibrit, konum saldırılarında ortanca 7,2 saniyede ve drone 4,3 metre kaymışken alarm verir.

![Kayma hızına göre yakalama oranı](docs/img/kayma_hizi.png)

Sağdaki grafikte ML ve hibrit aynı çizgidedir: hibrit o saldırı türünde yalnızca ML'i kullanır.

![Örnek uçuş](docs/img/ornek_ucus.png)

**Dış test.** Başka bir ekibin [1] simülasyonda uyguladığı saldırılar (72 saldırılı uçuş). Hiçbir model bu veriyle
eğitilmedi ve hiçbir yöntem buradaki 56 normal uçuşta yanlış alarm vermedi.

| Yöntem | Yakalanan |
|---|---|
| Otokodlayıcı | %99 |
| ML | %88 |
| Fizik kuralı | %78 |
| DL (TCN) | %58 |
| Hibrit | %33 |

İki test farklı yöntemi öne çıkarıyor. Hibrit gerçek uçuşlarda en iyisi, ama derin ağ simülasyona iyi taşınmadığı
için orada geride kalıyor. İki sınavda birden dengeli kalan yöntem ML'dir.

## Veri denetimi: yüksek puan her zaman başarı değil

Yayınlanan simülasyon verisinde aynı model, yalnızca sınav biçimi değiştirilerek ölçüldü:

![Veri denetimi](docs/img/veri_denetimi.png)

- **Rastgele bölme puanı şişirir.** Aynı uçuşun komşu saniyeleri hem eğitime hem teste düşünce AUROC 0,942
  görünüyor. Uçuş planları ayrılınca 0,822'ye iniyor.
- **Saat bile puan alıyor.** Hiçbir sensöre bakmayıp yalnızca uçuş süresini bilen bir model 0,645 alıyor, çünkü
  saldırılar uçuşların hep başında başlıyor.
- **Bu verideki saldırı eksik gizlenmiş.** Konum kaydırılırken GPS hızına dokunulmuyor, ikisi çelişiyor. Daha zeki
  saldırganı sınamak için hızı da sahteleyen bir [saldırı üreteci](src/gokkalkan/saldiri.py) yazıldı.

## Sınırlar

- Hızı da tutarlı biçimde sahteleyen ve 1 m/s ya da daha yavaş kaydıran saldırgan **yakalanamıyor** (%0-3). Bu kayma,
  sıradan bir IMU'nun hatasından ayırt edilemiyor. Kamera ya da ikinci bir konum kaynağı gerekir.
- Gerçek uçuşlardaki saldırılar kayda sonradan eklendi; drone'un GPS'e göre rotasını iyi izlediği varsayılır.
  Havada, gerçek sinyalle yapılmış bir deneme yoktur.
- Dış test ilk sürümde bir hatayı ortaya çıkardı (ML %3-12 bandına düşüyordu). Hata, simülasyon planlarının
  yarısıyla arandı; yukarıdaki dış test sonuçları diğer yarıdandır. Kilitli gerçek uçuş testi iki sürümde de
  çalıştırıldı, ama hiçbir ayar ona bakılarak seçilmedi. İlk sürümün sonuçları: `results/test_v1.json`.
- GPS kesintilerini denetleyen kural elle yazılmıştır. Uçuş başına üç yapay kesintide, kesinti süresine göre
  uçuşların %1,5-6,5'inde yanlış alarm verdi, %8-28'i de "doğrulanamıyor" durumunda bitti.
- IMU verisi de kesilirse GPS'i denetleyecek tanık kalmaz; sistem dışarıdan onay ister. Kaydında doğal veri boşluğu
  olan 42 geliştirme uçuşunun tümü bu yüzden "doğrulanamıyor" durumunda bitti (yanlış alarm yok).
- Araştırma ve eğitim projesidir. Uçuş güvenliği için kullanılmaz ve otomatik karşı önlem almaz.

## Çalıştırma

Python 3.10+ gerekir. Eğitilmiş model ve örnek bir uçuş depodadır.

```bash
git clone https://github.com/f4tih66/GokKalkan.git && cd GokKalkan
pip install -e ".[dl]"

python -m gokkalkan ornek/px4_0e28abc7-4053-4162-a900-ae73f85d8113.npz                             # saldırısız
python -m gokkalkan ornek/px4_0e28abc7-4053-4162-a900-ae73f85d8113.npz --saldiri konum --hiz 0.5   # saldırılı
```

Program uçuşu canlıymış gibi oynatır. Bir adımın işlenmesi dizüstü işlemcisinde yaklaşık 6 ms sürüyor; ölçümler
200 ms'de bir geliyor.

Bütün sonuçları baştan üretmek için (yaklaşık 2,6 GB simülasyon verisi ve 1150 uçuş kaydı iner):

```bash
pip install -e ".[dl,veri,grafik,dev]"
python scripts/01_gercek_ucus.py --aday 1150
python scripts/02_simulasyon.py
python scripts/03_veri_denetimi.py
python scripts/04_egit.py
python scripts/05_test.py
python scripts/07_kesinti.py
python scripts/06_grafik.py
pytest
```

PX4 arşivi büyüdükçe uçuş seçimi değişebilir. Bu çalışmada denenen kayıtlar: `data/gercek_ucus_listesi.json`.

## Testler

54 otomatik test, kodun çalışmasının yanında sonuçların güvenilirliğini de sınar: modeller geleceğe bakmıyor,
uçuş süresini ve mutlak konumu kullanmıyor, canlı izleme toplu hesapla aynı sonucu veriyor, veri kesintisi ve
bozuk ölçüm "güvenli" sayılmıyor.

## Belgeler

- [Proje tanımı ve tasarım kararları](docs/TASARIM.md)
- [Literatür ve veri seti araştırması](docs/LITERATUR.md)
- [Model kartı](docs/MODEL_KARTI.md)

## Veri ve lisans

Kod MIT lisanslıdır. Gerçek uçuşlar [PX4 Flight Review](https://logs.px4.io/) arşivinden gelir (CC-BY). `ornek/`
altındaki uçuş bu arşivdeki `0e28abc7-4053-4162-a900-ae73f85d8113` kaydından dönüştürüldü: 5 Hz'e indirildi ve
mutlak konum çıkarıldı. Simülasyon verisi depoda paylaşılmaz, betikle kaynağından indirilir.

[1] A. Finn, M. Jia, Y. Li, J. Yuan, "Detecting Stealthy GPS Spoofing Attack Against UAVs Using Onboard Sensors",
IEEE INFOCOM Workshops, 2024.
