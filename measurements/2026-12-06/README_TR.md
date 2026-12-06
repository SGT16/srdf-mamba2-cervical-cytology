# Tamamlanan çıkarım ölçümleri — 6 Aralık 2026

Yedi koşul tamamlandı: beş tek model ve Full ile ön eğitimli MaxViT-T için
üç-model olasılık ortalaması. `profiles_full_precision.csv` tam hassasiyetli
ortalamaları, örnek standart sapmaları, parametreleri, tohumları ve bellek
ölçülerini verir. `timing_samples.csv` 700 ham zamanlama çiftini içerir.

Ana süre CUDA olay zamanıdır. Bellek, PyTorch tensörlerine ayrılan mutlak tepe
GPU belleğidir; ekran kartının toplam fiziksel kullanımını temsil etmez.
RTX A5500, 224×224 RGB, yığın 1, BF16 ileri geçiş, float32 softmax/ortalama,
30 ısınma ve 100 ölçüm kullanıldı. Her koşul ayrı süreçte çalıştı. Sekiz ortak
girdi, Full tohum 42 ve test katı 0 manifestinin sıralanmış ilk benzersiz
yollarından seçildi; tamamı karsinoma in situ sınıfındadır. Bunlar maliyet
ölçümü girdileridir; doğruluk veya sınıf temsili değerlendirmesi yapılmadı.

Lite eğitimli ağırlıkla ölçüldü. Bu dosyanın ana OOF değerlendirmesinde kullanılan
ağırlıkla birebir kimliği doğrulanamadığından süre/bellek ile ana OOF başarımı
aynı checkpointin doğruluk–maliyet çifti olarak birleştirilmez. Ayrı bir eğitim
koşusundan geldiği de kanıtlanmış değildir. Lite, PlainMamba-L1 ve omurgası
eşlenmiş PlainMamba'nın üçlü ensemble koşulları ölçülmedi; tek model değerlerini
üçle çarparak tamamlanmamalıdır. 100 tekrar eğitimler arası değişkenliği ölçmez.

Bu yedi profil ana maliyet tablosundaki önceki tek-model profillerinin yerini
alır. Ek Tablo S6'daki 13 modelin eğitim koşusu maliyetleri ve ayrı B6
karşılaştırması kendi protokolleriyle korunur; yeni profillerle tek sıralamada
birleştirilmez. Gecikme farkları yalnız Mamba-2, paylaşım veya füzyona atfedilmez.

Ayrıntılı protokol/sınırlar `protocol_and_limits.json`, eksik ensemble kayıtları
`condition_coverage.json`, kimlik özetleri `checkpoint_provenance_sanitized.json`
içindedir. Yerel dosya yolları, kullanıcı adları, ağırlıklar ve görüntüler yoktur.

Gerçek v3 ölçüm kaynakları depo kökünde `tools/inference_cost_20261206/` altındadır.
Eski `tools/inference_cost/` arşivlenmiş hazırlama talimatıdır. Bu dosyaları
okumak GPU ölçümü veya eğitim başlatmaz. Özel eşleme,
ağırlık ve girdi dosyaları sağlanmadığı için tek komutla eksiksiz yeniden
çalıştırılabilir bir paket olduğu ileri sürülmez.
