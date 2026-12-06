# SRDF-Mamba: yeniden üretim eki

Bu klasör, çalışmayla birlikte sunulan yeniden üretim ekidir. Deponun ana README dosyasını tamamlar. Herkese açık deponun başlangıç durumu, `d1db85a14a0eff8dcf2dcf2970712bb681045b41` commit'inde salt okunur olarak incelendi. Aşağıdaki depo kapsamı bulguları bu sabit sürüme aittir.

Depoya eklerken `reproducibility_addendum/` klasörünü bütün içeriğiyle depo köküne yerleştirin. Dosyalar bu alt klasörde kalır; kökteki README korunur. Sayısal analizleri yeniden çalıştırmak için ayrıca çalışma sürümünün `analysis/` girdileri gerekir.

- **REPRODUCIBILITY.md** kapsamı, kurulumu ve CPU üzerinde yeniden hesaplama komutlarını verir.
- **experiment_registry.csv**, kişisel yol veya görüntü kimliği içermeyen 1.965 koşu kaydıdır. **experiment_blocks.csv**, bu toplama dahil olmayan 195 RIVA mini-yama koşusunu ayrı tutar.
- **data/** klasörü dört eşlenmiş kontrol farkını, 159 güncel eşleştirilmiş karşılaştırmayı ve bunların 477 tohum düzeyi farkını CSV olarak içerir. Bunlar toplulaştırılmış sonuçlardır; hücre görüntüsü veya örnek düzeyi olasılık içermez.
- **source_coverage.json**, eldeki pakette doğrulanan kaynak özetleriyle küçültülmüş paketten yeniden denetlenemeyen önceki kapsam beyanlarını ayırır. 855/780 ayrımı yeni baştan doğrulanmış gibi sunulmamıştır; 330 ek kayıt için de yeni bir toplu kaynak-kod eşleşmesi iddiası kurulmamıştır.
- **source_manifest_verification.csv**, 66 dosyalık kaynak sürümü ve 32 dosyalık temel sürüm için SHA-256 kontrollerini içerir.
- **public_repository_snapshot.json**, incelenen açık depo sürümünü ve kapsam farklarını kaydeder. Bu sürümün profillerinde Large Annotated TCT hâlâ vardır; B6 ile eşlenmiş kontrol/takip betikleri bulunmaz. Dolayısıyla mevcut profil komutları güncel beş protokollü makalenin bütün deneylerini tek başına tanımlamaz.
- **make_manifest.py**, seçilen yerel klasörün veya ZIP'in sıralı SHA-256 dökümünü ve istenirse ağırlık envanterini üretir. Dosyaları sırayla okur; dışarı yüklemez, arşiv çıkarmaz, model çalıştırmaz.
- **recompute_matched_four_family.py**, ayrı verilen analiz girdilerinden Full/Lite–eşlenmiş PlainMamba karşılaştırmalarını CPU üzerinde yeniden hesaplar.
- **checkpoint_inventory.csv** veri satırı içermez; incelenen çalışma paketinde ağırlık dosyası yoktur. İncelenen başlangıç depo ağacında da ağırlık dosyası izlenmemektedir. Kullanıcının çalışma paketi dışındaki yerel sonuç dizinleri incelenmedi.

Yayın adı SRDF-Mamba'dır. Mevcut çalıştırılabilir dosya/kayıt kimlikleri izlenebilirlik için `srdf_mamba2_*` biçiminde korunmuştur. Bu ekteki yardımcı betikler eğitim veya yeni GPU ölçümü başlatmaz ve dosyaları çevrimiçi yüklemez. Depo lisansı oluşturulmamıştır.
