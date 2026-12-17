# Literatür ve veri seti araştırması

Kaynaklar IEEE Xplore, ACM, MDPI, arXiv ve Zenodo'da yayımlanan çalışmalardır; künyeler Crossref ve arXiv
kayıtlarıyla karşılaştırıldı. Web of Science abonelik gerektirdiği için doğrudan taranmadı. [1] tam metin
okundu, diğerlerinde özet ve künye düzeyinde kalındı.

## Neden İHA ve GPS?

Sivil GPS sinyali şifreli ya da imzalı değildir; güçlü bir verici sahte sinyal yayınlayabilir. Kerns ve ark. [2]
bir İHA'nın GPS aldatmayla ele geçirilebileceğini gösterdi. Noh ve ark. [3] aynı fikri tüketici drone'larını
güvenli biçimde uzaklaştırmak için kullandı.

Değerlendirilen diğer alan hastane ağlarıydı (IoMT). CICIoMT2024 indirmek için kişisel bilgi formu istiyor,
WUSTL-EHMS-2020 ise yalnızca ortadaki adam saldırılarını içeriyor. İHA tarafında hem açık saldırı verisi hem
de çok sayıda gerçek uçuş kaydı bulunduğu için bu alan seçildi.

## Saldırı tespiti

| Çalışma | Yaklaşım | Bu projeyle ilgisi |
|---|---|---|
| Finn ve ark. 2024 [1] | Gizli kaydırma saldırısı, 360 simülasyon uçuşu, XGBoost ve RNN türevleri | Dış test verisi ve taban çizgisi |
| Whelan ve ark. 2020 [4] | Yalnızca normal uçuşla eğitilen yenilik tespiti | Denetimsiz modelin çıkış noktası |
| Sung ve ark. 2022 [5] | 1B evrişimli ağ | Zaman serisinde evrişimin uygunluğu |
| Sun ve ark. 2023 [6] | Küçük İHA'lar için derin öğrenme | DL karşılaştırması |
| Jung ve ark. 2024 [7] | PX4'te GPS aldatmanın incelenmesi ve tespiti | Uçuş kontrolcüsü davranışı |
| Choi ve ark. 2018 [8] | Kontrol değişmezleri | Fizikle tutarlılık fikri |
| Khazraei ve ark. 2024 [9] | Gizli saldırının kuramsal sınırları | Her saldırının yakalanamayacağı |

## Değerlendirme hataları

Arp ve ark. [10], güvenlikte makine öğrenmesinin sık yapılan hatalarını derler; veri sızıntısı ve sahte
ilişkiler bunların başında gelir. Kapoor ve Narayanan [11] sızıntının birçok bilim dalında sonuçları
şişirdiğini gösterir. Bu proje değerlendirme kurallarını bu iki çalışmaya göre kurar.

## Veri setleri

| Veri | Kullanım | Lisans |
|---|---|---|
| [UAV-GPS-Spoofing-Dataset](https://github.com/anthony-finn/UAV-GPS-Spoofing-Dataset) [1] | Denetim ve dış test | Belirtilmemiş; bu yüzden depoda paylaşılmaz, betikle indirilir |
| [PX4 Flight Review](https://logs.px4.io/) | Eğitim, eşik seçimi, kilitli test | CC-BY |

[UAV Attack Dataset](https://ieee-dataport.org/open-access/uav-attack-dataset) (Whelan ve ark.) canlı saldırı
içeren önemli bir kaynaktır. İndirmek için IEEE hesabı gerektiğinden bu sürümde kullanılmadı.

## Kaynakça

1. A. Finn, M. Jia, Y. Li, J. Yuan, "Detecting Stealthy GPS Spoofing Attack Against UAVs Using Onboard Sensors", IEEE INFOCOM Workshops, 2024. doi:10.1109/infocomwkshps61880.2024.10620818
2. A. J. Kerns, D. P. Shepard, J. A. Bhatti, T. E. Humphreys, "Unmanned Aircraft Capture and Control Via GPS Spoofing", Journal of Field Robotics, 2014. doi:10.1002/rob.21513
3. J. Noh ve ark., "Tractor Beam: Safe-hijacking of Consumer Drones with Adaptive GPS Spoofing", ACM TOPS, 2019. doi:10.1145/3309735
4. J. Whelan ve ark., "Novelty-based Intrusion Detection of Sensor Attacks on Unmanned Aerial Vehicles", ACM Q2SWinet, 2020. doi:10.1145/3416013.3426446
5. Y.-H. Sung ve ark., "GPS Spoofing Detection Method for Small UAVs Using 1D Convolution Neural Network", Sensors, 2022. doi:10.3390/s22239412
6. Y. Sun ve ark., "A Deep-Learning-Based GPS Signal Spoofing Detection Method for Small UAVs", Drones, 2023. doi:10.3390/drones7060370
7. Jung ve ark., "An Analysis of GPS Spoofing Attack and Efficient Approach to Spoofing Detection in PX4", IEEE Access, 2024. doi:10.1109/access.2024.3382543
8. H. Choi ve ark., "Detecting Attacks Against Robotic Vehicles: A Control Invariant Approach", ACM CCS, 2018. doi:10.1145/3243734.3243752
9. A. Khazraei, H. Meng, M. Pajic, "Black-box Stealthy GPS Attacks on Unmanned Aerial Vehicles", 2024. arXiv:2409.11405
10. D. Arp ve ark., "Dos and Don'ts of Machine Learning in Computer Security", 2020. arXiv:2010.09470
11. S. Kapoor, A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns, 2023. doi:10.1016/j.patter.2023.100804
12. S. Bai, J. Z. Kolter, V. Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", 2018. arXiv:1803.01271 (TCN mimarisi)
