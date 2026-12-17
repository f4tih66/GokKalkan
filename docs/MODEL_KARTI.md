# Model kartı

| | |
|---|---|
| Görev | Çok rotorlu İHA'da GPS konum bütünlüğünün uçuş sırasında denetlenmesi |
| Girdi | 5 Hz: GPS konumu ve hızı (doğu, kuzey), IMU'dan toplanan yatay hız değişimi, ölçüm geçerliliği |
| Çıktı | güvenli, doğrulanamıyor ya da ALARM |
| Eğitim verisi | 241 gerçek uçuş (241 araç) ve bunlara eğitim sırasında eklenen saldırılar |
| Test verisi | 108 gerçek uçuş (108 araç, 6,1 saat); 72 saldırılı ve 56 normal simülasyon uçuşu |
| ML | Saldırı türü başına bir LightGBM; 400 ağaç |
| DL | 7 katmanlı nedensel TCN; alıcı alan 51 saniye |
| Denetimsiz DL | 20 saniyelik pencerelerde otokodlayıcı; yalnızca normal uçuşla eğitilir |
| Hibrit | Konum kanalında ML ve DL ortalaması, hız kanalında yalnızca ML |
| Eşik | Çapraz doğrulamada normal uçuşların en fazla %5'inde alarm |

## ML ve DL bu projede nasıl ayrılıyor?

İki yöntem de veriden öğrenir; fark neyin elle verildiğindedir. ML'e farklı uzunluktaki pencerelerde hesaplanmış
özellikler verilir. DL bu özellikleri hazır almaz, uyuşmazlık sinyallerinin zaman dizisinden kendisi çıkarır.
Otokodlayıcı ise saldırı örneği görmez: normal uçuşu öğrenir, ona benzemeyeni işaretler.

## Uygun olmayan kullanım

- Quadrotor dışındaki araçlar (eğitimde yok)
- Tek başına uçuş güvenliği kararı vermek
- Hızı da sahteleyen yavaş saldırılara karşı koruma beklemek

## Güvenlik notları

- Model dosyaları pickle içermez; ağ ağırlıkları `weights_only=True` ile yüklenir.
- Bozuk ölçüm, veri kesintisi ve hesaplanamayan skor güvenli sayılmaz.
- 5 saniyeden uzun GPS kesintisinden ya da IMU'nun da eksik olduğu herhangi bir kesintiden sonra konumun ve hızın dışarıdan onaylanması istenir (`Izleyici.konumu_onayla`).
- IMU'nun güvenilir olduğu varsayılır. Uçuş yazılımına giren bir saldırgana karşı koruma sağlamaz.
