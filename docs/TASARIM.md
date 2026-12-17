# GökKalkan: proje tanımı ve tasarım

Bu belge kod yazılmadan önce hazırlandı. Amaç, kurallar ve başarı ölçütleri burada sabitlenir.
Sonradan değişen her karar en alttaki "Değişiklik günlüğü" bölümüne yazılır.

## 1. Görev

> Bir İHA'nın kendi üzerindeki sensörleri (GPS, IMU, manyetometre, barometre) kullanarak **gizli GPS
> aldatma** saldırısını uçuş sırasında tespit eden bir sistem geliştir. Saldırgan konumu bir anda
> sıçratmaz; her GPS ölçümünü çok az kaydırır. Uçuş kontrolcüsünün filtresi (EKF) bunu normal sayar ve
> İHA rotasındaymış gibi görünürken gerçekte başka yere gider.
>
> Sistem fizik tabanlı özellikler, makine öğrenmesi ve derin öğrenmeyi aynı kurallarla karşılaştırsın.
> Sonuçlar, modelin hiç görmediği uçuş planlarında ölçülsün. Alarm, pilotun güvenebileceği kadar seyrek
> yanlış çalsın. Yöntemin çalışmadığı yerler de yazılsın.

## 2. Korunan sistem ve tehdit modeli

| Başlık | Karar |
|---|---|
| Korunan sistem | GPS ile otonom görev uçan çok rotorlu İHA |
| Korunan değer | Konum bilgisinin bütünlüğü |
| Saldırgan | Sahte GPS sinyali yayınlayabilir, yavaş kaydırma uygulayabilir |
| Saldırganın yapamadıkları | IMU, manyetometre ve barometreyi değiştiremez, uçuş yazılımına giremez |
| Kapsam dışı | Ağ/telemetri saldırıları, kamera tabanlı konumlama, otomatik karşı önlem |

## 3. Çözülecek mühendislik problemi

1. **Gizlilik.** Tek bir ölçüme bakınca saldırı görünmez; kanıtı zaman içinde biriktirmek gerekir.
2. **Ezber.** Veri rastgele bölünürse aynı uçuşun komşu saniyeleri hem eğitime hem teste düşer. Model
   saldırıyı değil uçuşu tanır ve sonuç olduğundan iyi görünür.
3. **Kestirme yollar.** Saldırılar uçuşun belirli bir bölümünde başlıyorsa, model yalnızca "kaç saniyedir
   uçuyoruz" bilgisinden yüksek puan alabilir. Mutlak konum da aynı riski taşır.
4. **Yanlış alarm.** Pencere başına %5 yanlış alarm, uçuş sırasında sürekli çalan bir alarm demektir.

## 4. Yöntem

```
sensörler -> ortak zaman ekseni -> fizik katmanı -> { ML, DL } -> kanıt biriktirme -> alarm
```

- **Fizik katmanı:** IMU ivmesi dünya eksenine çevrilir ve GPS'in söylediği hareketle karşılaştırılır.
  İki kaynak arasındaki fark (artık) saldırı kanıtıdır.
- **ML:** Pencere özellikleri üzerinde gradient boosting.
- **DL:** Ham sensör dizisi üzerinde nedensel (geleceğe bakmayan) bir evrişimli ağ.
- **Denetimsiz DL:** Yalnızca normal uçuşla eğitilen otokodlayıcı. Etiketli saldırı gerektirmez.
- **Karar katmanı:** Pencere skorlarını zaman içinde toplayan CUSUM alarmı.

## 5. Değerlendirme kuralları

1. Bölme birimi uçuş planıdır. Aynı planın normal ve saldırılı uçuşları aynı parçada kalır.
2. Ölçekleme, özellik seçimi, eşik ve model seçimi yalnızca eğitim ve doğrulama parçalarında yapılır.
3. Test parçası, ayarlar donduktan sonra değerlendirilir.
4. Uçuş süresi ve mutlak konum özellik olarak kullanılmaz. Yalnızca süreyi gören bir "saat" modeli
   taban çizgisi olarak raporlanır; bizim modellerimiz onu geçmek zorundadır.
5. Güven aralıkları pencere üzerinden değil, uçuş planı üzerinden yeniden örneklemeyle hesaplanır.
6. Ayrıca bir uçuş tipi tamamen dışarıda bırakılarak genelleme ölçülür.
7. Gerçek drone kayıtlarında yanlış alarm davranışı ayrıca denetlenir.

## 6. Başarı ölçütleri

| Ölçüt | Hedef |
|---|---|
| Rastgele bölme ile plan bazlı bölme arasındaki fark | Ölçülür ve raporlanır |
| Önerilen model, aynı bölmede ham özellikli taban çizgisine göre | Daha yüksek AUROC |
| Önerilen model, "saat" taban çizgisine göre | Daha yüksek AUROC |
| Uçuş düzeyinde yanlış alarm | Doğrulamada uçuşların en fazla %5'i |
| Tespit gecikmesi | Ortanca ve 90. yüzdelik raporlanır |
| Otomatik testler | Nedensellik ve sızıntı testleri dahil hepsi geçer |

Bir hedef tutmazsa README'de tutmadığı yazılır.

## 7. Teslim edilecekler

Veri indirme betiği, eğitim ve değerlendirme hattı, testler, CI, sonuç tabloları ve grafikler, akış
halinde çalışan bir demo, literatür özeti, model kartı.

## Değişiklik günlüğü

Kilitli test açılmadan önce, veri incelemesi ve geliştirme uçuşlarındaki denemelerle alınan kararlar:

- **Eğitim verisi gerçek uçuşlar oldu.** Simülasyon verisindeki saldırı GPS hızını sahtelemiyor ve basit bir
  tutarlılık kontrolüyle görülebiliyor. Daha zor olan, hızı da sahteleyen saldırı için gerçek PX4
  kayıtlarına saldırı ekleyen bir üreteç yazıldı. Simülasyon verisi dış test olarak ayrıldı.
- **CUSUM yerine çok ölçekli kayan pencereler** kullanıldı: gerçek IMU'nun yavaş eğilimi CUSUM'da birikiyor.
- **İki kanallı karar.** Tek eşikte, hızı da sahteleyen saldırı neredeyse hiç yakalanmıyordu. Her saldırı
  türü kendi yanlış alarm bütçesini aldı.
- **Pusula düzeltmesi** eklendi. Pusulası hatalı uçuşlarda artığı küçültüyor, ancak toplam tespit oranında
  ölçülebilir bir artış sağlamadı.
- **Hibrit ağırlıkları:** konum kanalında ML ve DL ortalaması, hız kanalında yalnızca ML.
- **"Doğrulanamıyor" durumu** eklendi: veri kesintisi güvenli sayılmaz.

Testler bir kez açıldıktan sonra:

- Dış testte ML ve DL başarısız oldu. Simülasyon planlarının "tanı" yarısında üç kusur bulundu: gürültü kestirimi
  uçuş başında sıfırdan başlıyordu, konum kanalı ilgisiz IMU özellikleriyle kendini bastırıyordu ve eğitimde ilk
  30 saniyede başlayan saldırı yoktu. Üçü düzeltildi, modeller yeniden eğitildi.
- İkinci testten sonra hiçbir ayar değiştirilmedi.

### Ölçütlerin sonucu

| Ölçüt | Sonuç |
|---|---|
| Bölmeler arası fark ölçülür | Tuttu: 0,942 ve 0,822 |
| Ham özellikli taban çizgisinden ve "saat"ten yüksek AUROC | Karşılaştırılamadı: önerilen modeller farklı veride (gerçek uçuş) ve farklı etiketle ölçüldü |
| Yanlış alarm en fazla %5 | Tuttu: kilitli testte hibrit %0,9 |
| Gecikme raporlanır | Konum saldırısında hibrit: ortanca 7,2 sn, 90. yüzdelik 26,8 sn |
| Testler geçer | 54 test |
