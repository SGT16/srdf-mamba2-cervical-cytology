> **Arşiv notu — 6 Aralık 2026:** Bu klasör, tamamlanmış ölçümlerden önce
> hazırlanmış araç ve talimat sürümüdür. Güncel yedi koşulun sonuçları
> `measurements/2026-12-06/` altında, bu koşullarda kullanılan v3 Python
> kaynakları `tools/inference_cost_20261206/` altındadır (depo köküne göre).
> Aşağıdaki hazırlama/doğrulama bilgileri kendi tarihsel sürümüne aittir;
> yeni yedi koşulun çalıştırma kaydı veya tam on koşulun tamamlandığı iddiası değildir.
> Bu dosyayı okumak veya paketi çıkarmak ölçüm/eğitim başlatmaz.

# SRDF-Mamba: checkpoint envanteri ve çıkarım maliyeti ölçümü

Bu paket **eğitim başlatmaz**. Optimizasyon, geri yayılım, veri seti indirme ve ağırlık indirme yoktur. Mevcut dosyaları okur; sonuçlarını yeni, tarihli klasörlere yazar. Var olan ağırlıkları ve sonuç dosyalarını değiştirmez.

Amaç, Full, Lite, bağımsız PlainMamba-L1, Full omurgasındaki uyarlanmış PlainMamba ve **ImageNet ön eğitiminden sonra servikal veriyle eğitilmiş MaxViT-T** için aynı koşullarda tek-model ve üç-model çıkarım süresi/belleği ölçmektir. Birincil ölçüm Herlev, test katı 0, seed 42/123/2025, 224×224 girdi, batch=1 ve **bf16 otomatik karma hassasiyet** üzerindedir. Önceki ana maliyet ölçümündeki bf16 ayarı korunmuştur; GPU desteklemiyorsa başka hassasiyete sessizce geçilmez, ölçüm durur. Tek modelde seed42; ensemble'da bu üç seed'in olasılık ortalaması kullanılır. Doğruluk veya makro-F1 yeniden hesaplanmaz.

## En kısa kullanım

ZIP'i açın ve `inference_cost` klasörüne girin. Eğitilmiş ağırlıklarla uyumlu CUDA ve Mamba kurulumu bulunan mevcut WSL ortamını kullanmak için bu klasörde PowerShell açın:

```powershell
.\run_measurement.ps1 -ProjectRoot "C:\research" -WslPython "/home/USER/project/.venv/bin/python"
```

**Bu yollar örnektir.** `C:\research` yerine sonuçlarınızın bulunduğu üst klasörü, `/home/USER/project/.venv/bin/python` yerine CUDA ve Mamba içeren mevcut Python ortamınızın tam yolunu yazın. Üst klasör taraması birden fazla alt proje/sonuç klasörünü kapsayabilir. Klasör adı model veya protokol kanıtı sayılmaz: seçim yalnız `result.json` içindeki kesin model anahtarı, Herlev protokolü, test katı 0, seed42/123/2025 ve MaxViT için `pretrained=true` alanlarıyla yapılır. İlgisiz projelerin ağırlıkları ölçüme seçilmez. Aynı koşulun farklı serileri bulunursa belirsizlik raporlanır.

Bu komut önce CPU üzerinde envanter çıkarır. Beş modelin üçer ağırlığı tek anlamlı biçimde bulunursa GPU çıkarım ölçümüne geçer. Eksik veya farklı eğitim serilerine ait birden fazla aday varsa ölçüme başlamadan durur. Bu durumda **`inventory_.../inventory_report.zip`** dosyasını gönderin; hangi dosyaların gerektiği raporda yazılıdır.

Eğitim ortamınız Windows içinde CUDA ve Mamba ile çalışıyorsa, o ortamı etkinleştirip:

```powershell
.\run_measurement.bat "C:\research"
```

WSL yolu açıkça verilmeden başka bir ortama geçilmez. Windows ortamında farklı Python için PowerShell betiğine `-PythonExe "C:\...\python.exe"` verilebilir. PowerShell yürütme ilkesi betiği engelliyorsa ilkeyi değiştirmek yerine aşağıdaki iki Python komutunu doğrudan çalıştırın.

## Yalnız CPU envanteri

```text
python inventory.py --root "C:\research\results" --protocol herlev --fold 0 --out inventory_results
```

Birden fazla proje/sonuç klasörü için `--root` tekrarlanabilir. Envanter PyTorch istemez; Python standart kütüphanesiyle çalışır. Checkpointleri açıp çalıştırmaz, yalnız dosya baytlarını okur. Dosya yolları, boyutlar, metadata kökeni, model, protokol, seed, fold ve kaynak özetleri yazılır.

Varsayılan olarak istenen model/protokol/fold/seed adaylarının SHA-256'sı hesaplanır. Diğer checkpointler `hash_not_computed` açıklamasıyla listelenir; tüm ağırlıkları hashlemek için `--hash-all` verilebilir. Çok büyük bir arşivde bu ek disk okuması uzun sürebilir. Model veya seed bilgisi klasör adından tahmin edilmez.

Çıktılar:

- `checkpoint_inventory.json` ve `.csv`: bulunan dosyalar ve kesin metadata kökenleri.
- `checkpoint_mapping.json`: ölçüm için 15 checkpointin eşlemesi veya çözülmesi gereken eksik/çoklu adaylar.
- `inventory_report.zip`: değerlendirme için gönderilecek küçük envanter paketi; ağırlık dosyaları içermez.

## Eşlemeyi kontrol etmek

`checkpoint_mapping.json` içindeki `selection_problems` boş olmalıdır. Farklı eğitim serilerinden iki farklı ağırlık varsa tarih veya başarıma göre otomatik tercih yapılmaz. İstenen serinin tam yolunu ve SHA-256'sını envanterden seçin; karşılık gelen kayıtları `entries` içinde tutun ve çözülen `selection_problems` listesini temizleyin. `ready` yalnız bilgilendiricidir; kod bütün eşlemeyi yeniden denetler.

Her model için 42, 123 ve 2025 seed'leri; aynı test katı, aynı protokol, aynı sınıf sırası ve 224 görüntü boyutu gerekir. Aynı ağırlığın üç kopyası bağımsız üç model sayılmaz. Checkpointin SHA-256'sı değişmişse, komşu `result.json` değişmişse, sınıf başlığı veya tensor anahtarları uyuşmuyorsa ölçüm durur.

Varsayılan MaxViT, **ImageNet başlangıçlı ve sonra servikal veriyle eğitilmiş paneldir**. Yalnız ImageNet ağırlığı, hedef görevde eğitilmiş checkpoint yerine kullanılmaz. Sıfırdan eğitilmiş MaxViT'yi seçmek için envanter komutuna açıkça `--maxvit-scratch`, PowerShell betiğine `-MaxvitScratch` ekleyin. BAT karşılığı `run_measurement.bat "C:\research" "" scratch` biçimindedir; ikinci argüman hazır eşleme dosyasına ayrılmıştır. Hazır eşleme dosyası ile wrapper'ın MaxViT tercihi çelişirse ölçüm durur. Ölçüm çıktısında başlangıç türü ayrı kaydedilir.

Yalnız ağırlık dosyası bulunup `result.json` yoksa onun eğitim kökenini dosya adından çıkarmayın. Açık, doğrulanmış bir kullanıcı eşlemesi gerekir: `metadata_origin` alanı `explicit user mapping`, `trained_weights_evidence` alanı eğitim günlüğü/kayıt bağlantısı olmalı; diğer gerekli alanlar ve SHA-256 eksiksiz olmalıdır. Bu kullanıcı beyanı çıktıdaki köken alanında görünür kalır.

## GPU ölçümü

```text
python measure.py run --mapping inventory_results/checkpoint_mapping.json --out measured_results
```

`--out` yeni veya boş bir klasör olmalıdır. Aynı klasöre sessizce sonuç eklenmez. Bir GPU seçmek için `--device 0` verilebilir.

Ölçüm, varsayılan olarak Full seed42'nin yanındaki `test_predictions.xlsx` içinden kalıcı test görüntülerini kullanır. `inputs.manifest` ile aynı test katına ait başka bir kayıtlı CSV/XLSX verilebilir. Görüntü yolu sütunu varsayılan `path`'tir. `split` sütunu varsa yalnız `test` satırları seçilir. Görüntüler başarıma göre seçilmez; benzersiz yollar sıralanarak ilk sekiz görüntü alınır. Ön işleme kaynak koddaki değerlendirme dönüşümüyle aynıdır: bicubic resize, center crop, RGB tensor, ImageNet ortalama/standart sapması. Ön işleme ve disk okuma zamanlanan bölgenin dışındadır.

WSL/Linux üzerinde manifestteki açık `C:/...` veya `C:\...` yolları aynı yolu gösteren `/mnt/c/...` biçimine çevrilir. Linux yolları korunur. Eksik bir kökün yerine başka bir klasör tahmin edilmez. Eski veri kökü gerçekten değişmişse eşlemeye açık bir yol dönüşümü ekleyin:

```json
"inputs": {
  "kind": "real_manifest",
  "manifest": "C:/research/results/herlev/full/seed_42/fold_0/test_predictions.xlsx",
  "path_column": "path",
  "path_replacements": [
    {"from": "/previous/data/root/", "to": "C:/research/data/"}
  ]
}
```

Gerçek görüntüler o ortamda bulunmuyorsa **açıkça** `--synthetic-inputs` seçilebilir. Bu seçenek tüm modellere aynı, sabit tohumlu Gaussian tensorları verir ve çıktıyı `synthetic_cost_input` olarak etiketler. Eksik görüntü halinde kendiliğinden sentetik girdiye geçilmez. Her iki seçenek de yalnız maliyet ölçümüdür; klinik doğruluk iddiası oluşturmaz.

## Ölçümün teknik kapsamı

- Beş model × iki kullanım düzeni = 10 ayrı alt süreç. Her koşul kendi temiz CUDA sürecinde çalışır.
- Bütün ağırlıklar `weights_only=True` veya güvenli safetensors okuyucusuyla CPU'ya yüklenir, tensor anahtarları `strict=True` ile doğrulanır. Eksik ağırlık yerine rastgele ağırlık kullanılmaz.
- Dondurulmuş model kaynakları paketin `code_snapshot` klasöründedir. Kaynak hashleri `SOURCE_MANIFEST.json` ile doğrulanır. Eğitim giriş noktaları pakete alınmamıştır.
- SRDF forward'ındaki yön istatistiği toplama dalına bellekte açık bir bayrak eklenir. Modelin matematik işlemleri, parametreleri ve değerlendirme modu değiştirilmez. Dosya üzerinde kalıcı kaynak değişikliği yapılmaz.
- Her yüklü modelde, seçilen bütün girdiler için istatistik toplama açık/kapalı logits karşılaştırılır; son sınıf aynı olmalı ve önceden belirlenen tolerans sağlanmalıdır. Maksimum fark, tolerans ve bit düzeyinde eşitlik raporlanır. Bu denetim geçmeden zamanlama yapılmaz.
- Zamanlama sırasında yön istatistiklerinin CPU'ya kopyalanması kapalıdır. Varsayılan 30 ısınma ve 100 ölçüm vardır. GPU olay zamanı ve eşzamanlanmış duvar zamanı ayrı tutulur; ham ölçümler saklanır.
- Her iki kullanımda çıktı olasılıktır. Ensemble üç modelin float32 sınıf olasılıklarının ortalamasını alır. Süre, GPU'da hazır görüntüden bu çıktıya kadardır.
- Bellek için model yüklenmeden önceki tahsis, model/girdi yerleşik tabanı, mutlak tepe, başlangıca göre artış ve yerleşik tabanın üzerindeki geçici artış ayrı yazılır. Bunlar PyTorch tarafından tahsis edilen GPU tensor belleğidir; tüm fiziksel GPU/driver belleği değildir.
- GPU, Python, CUDA çalışma zamanı, kütüphane sürümleri, hassasiyet, checkpoint hashleri ve giriş hashleri kaydedilir. Ölçüm sistemleri arasında süre birleştirilmez.

## Gönderilecek dosya

Başarılı çalışmada `measurement_..._report.zip` veya `measured_results_report.zip` oluşturulur. JSON/CSV sonuçları, ham süreler, kimlik/hash bilgileri, eşdeğerlik denetimleri ve hata günlüklerini içerir. **Ağırlıkları, görüntüleri ve hazırlanmış görüntü tensorlarını ZIP'e koymaz.** Yerel dosya yolları raporda bulunduğundan bu ZIP inceleme içindir; herkese açık depoya otomatik yüklenmez.

`status.json` içindeki `status` değeri `complete` ve tamamlanan koşul sayısı 10 olmalıdır. Eksik koşul varsa bütün tablonun tamamlandığı söylenmez. Hata olduğunda da küçük bir tanı ZIP'i oluşturulur; bunu gönderin. CUDA veya Mamba ortamı eksikse paket paket yüklemeye ya da eğitime başlamaz.

## Bu pakette yapılan kontrol

Bu hazırlama ortamında NVIDIA GPU, PyTorch ve gerçek checkpointler bulunmadığından CUDA ölçümü çalıştırılamadı. **GPU yolu henüz gerçek donanımda doğrulanmış değildir.** Python sözdizimi ve yalnız CPU/standart kütüphane kullanan 11 metadata/bütünlük testi doğrulandı. Testler belirsiz eğitim serisini, eksik seed'i, değişen ağırlığı, farklı sınıf sırasını ve aynı ağırlığın üç seed diye verilmesini reddetmeyi; varsayılan ön eğitimli/açık sıfırdan MaxViT seçimini, üst dizindeki ilgisiz projelerin metadata üzerinden dışlanmasını ve açık Windows yollarının WSL karşılığına kök tahmini yapmadan çevrilmesini kapsar. İlk donanım çalışmasının çıktıları ayrıca incelenmelidir.

## Dağıtım ve kaynak bütünlüğü

Bu herkese açık kopyada yalnız kullanım örnekleri ve CPU testindeki yapay yol örnekleri genelleştirilmiştir. Model kaynakları, çıkarım/metadata kodu, wrapperlar, lisanslar ve `SOURCE_MANIFEST.json` hazırlanmış ölçüm paketiyle bayt düzeyinde aynıdır. Paket, gerçek görüntü, eğitilmiş ağırlık veya yerel envanter/ölçüm sonucu içermez. `PUBLICATION_CHECKLIST.json` hazırlama denetimini, `SHA256SUMS` paket dosyalarının özetlerini verir. PlainMamba/MMCV kaynak atıfları ve lisansları `code_snapshot` içinde korunmuştur.

`code_snapshot/plainmamba_l1/PROVENANCE.md` içindeki `plainmamba_upstream` ifadesi donmuş kaynak projenin tarihsel göreli dizinini tanımlar; bu küçük çıkarım paketinde upstream projenin tamamı bulunmaz. Gerekli uyarlanmış dosyalar, özgün commit bağlantıları, özgün kaynak özetleri ve lisanslar paket içindedir.
