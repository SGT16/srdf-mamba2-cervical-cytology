> **Arşiv notu — 6 Aralık 2026:** Bu klasör, tamamlanmış ölçümlerden önce
> hazırlanmış araç ve talimat sürümüdür. Güncel yedi koşulun sonuçları
> `measurements/2026-12-06/` altında, bu koşullarda kullanılan v3 Python
> kaynakları `tools/inference_cost_20261206/` altındadır (depo köküne göre).
> Aşağıdaki hazırlama/doğrulama bilgileri kendi tarihsel sürümüne aittir;
> yeni yedi koşulun çalıştırma kaydı veya tam on koşulun tamamlandığı iddiası değildir.
> Bu dosyayı okumak veya paketi çıkarmak ölçüm/eğitim başlatmaz.

# Ölçüm paketini indirme

[Çıkarım ölçüm ZIP'i](../inference_cost_package.zip) · [Kullanım açıklaması](README_TR.md)

GitHub dosya sayfasında ZIP için **Download raw file** düğmesini kullanın. Depoyu klonladıysanız aynı ZIP `tools/inference_cost_package.zip`, açık kaynak dosyaları `tools/inference_cost` altındadır. ZIP'i çıkardıktan sonra `inference_cost` klasöründe çalışın.

## WSL ortamıyla çalıştırma

Aşağıdaki yollar yer tutucudur; araştırma dosyalarınızın kökünü ve mevcut CUDA/Mamba Python ortamınızı yazın. Paket bağımlılık kurmaz, veri/ağırlık indirmez, eğitim başlatmaz.

```powershell
.\run_measurement.ps1 -ProjectRoot "C:\research" -WslPython "/home/USER/project/.venv/bin/python"
```

Windows üzerinde CUDA ve Mamba bulunan etkin bir Python ortamı için:

```powershell
.\run_measurement.bat "C:\research"
```

Yalnız CPU envanteri:

```text
python inventory.py --root "C:\research" --protocol herlev --fold 0 --out inventory_results
```

Varsayılan panel Full, Lite, PlainMamba-L1, Full omurgasındaki PlainMamba kontrolü ve ImageNet başlangıcından sonra hedef görevde eğitilmiş MaxViT-T'dir. Ölçüm Herlev kat 0, tohumlar 42/123/2025, 224×224 girdi, batch 1, bf16, tek model ve üç model içindir. Mevcut checkpointlerden biri eksik veya eşlemesi belirsizse envanter durumu açıklanır; rastgele ağırlıkla ölçüm yapılmaz.

## İnceleme için gönderilecek sonuç

- Eşleme tamamlanamıyorsa `inventory_.../inventory_report.zip`.
- Ölçüm tamamlanırsa `measurement_..._report.zip`.

Oluşturulan raporlar yerel dosya yolları içerebilir; bu raporlar otomatik yayımlanmaz. Gerçek CUDA ölçümü hazırlama ortamında çalıştırılmamıştır. CPU doğrulama sonuçları ve kapsamı `PUBLICATION_CHECKLIST.json` içindedir.
