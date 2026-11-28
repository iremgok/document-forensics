# Final sunumu için deney planı

Bu dosya, final sunumuna kadar yapılacak işleri sırayla anlatır: yerelde hemen üretilebilecek grafikler, Kaggle'daki deneyler (mimari karşılaştırması, ablasyon, transfer öğrenme, kurum bazlı test, seed tekrarı), yeni dekontların eklenmesi ve sonuçların sunuma taşınması.

**Kurallar**
- Eşik ve sıcaklık yalnızca val'de seçilir; testte hiçbir ayar yapılmaz.
- `data/` git'e girmez. Kaggle veri setleri **Private** olmalı, çünkü içlerinde kişisel veri var.
- Sunumdaki görsellerde isim ve IBAN alanlarını bulanıklaştırın.

---

## 0. Kodu GitHub'a gönderin (Kaggle her çalıştırmada repoyu klonlar)

Bu turda eklenen ve değişen dosyalar:

| Dosya | Ne yapar |
|---|---|
| `tools/make_figures.py` | Karışıklık matrisi, ROC, domain shift, kanal, sahtecilik türü, kalibrasyon grafikleri ve metrik tablosu (accuracy, dengeli doğruluk, macro F1, …) |
| `tools/explain_eval.py` | Grad-CAM panelleri + pointing game (nicel açıklanabilirlik) |
| `tools/model_complexity.py` | Parametre sayısı, GFLOPs, çıkarım süresi, model boyutu |
| `tools/merge_forged.py` | Yeni dekontların sahte varyantlarını v2 ile birleştirip v3 yapar |
| `tools/issuer_test_set.py` | Kurum bazlı test listesi (yeni banka "önce / sonra") |
| `train.py` | `--split-seed`: seed tekrarlarında test kümesi sabit kalır |
| `src/dataset.py` | `8_real_forged_v3` varsa onu kullanır |

Commit ve push işlemini kendiniz yapın. Kaggle hücresi çıktıda `git log -1` gösterir; orada en son commit'inizi görmelisiniz.

---

## 1. Yerelde hemen yapılacaklar (mevcut v1 / v2 sonuçlarıyla, GPU gerekmez)

```bash
# Öğrenme eğrileri (train/val kaybı + metrikler; en iyi epoch işaretli)
python tools/plot_history.py --run "Stage E v2=checkpoints/stageE_v2" --monitor val/decision_tpr_at_fpr02 --out results/figures/learning_curves_v2.png

# v2'nin tüm test kümeleri: karışıklık matrisi, ROC, domain shift, metrik tablosu
python tools/make_figures.py --eval "Stage E v2=results/stageE_v2" --eval "Stage E v2=results/stageE_v2_human" --eval "Stage E v2=results/stageE_v2_aiforge" --out results/figures

# v1 ile v2 aynı test kümelerinde (önce/sonra)
python tools/make_figures.py --eval "Stage E v1=results/common_stageE_v1" --eval "Stage E v2=results/common_stageE_v2" --eval "Stage E v1=results/stageE_human" --eval "Stage E v2=results/stageE_v2_human" --out results/figures_v1_v2

# Mimari maliyeti (ağırlık indirmez)
python tools/model_complexity.py --encoders efficientnet-b4 resnet34 mobilenet_v2 --out results/complexity

# Grad-CAM + pointing game (CPU'da görüntü başına ~15 sn)
python tools/explain_eval.py --checkpoint checkpoints/stageE_v2/best.pth --splits checkpoints/stageE_v2/splits.csv --sets test --sources real_forged synthetic --max-per-source 30 --out results/explain_v2
python tools/explain_eval.py --checkpoint checkpoints/stageE_v2/best.pth --splits results/protocol/human_test.csv --sets test --max-per-source 46 --out results/explain_v2_human
```

**Pointing game nasıl okunur:** Haritanın en sıcak noktası gerçek sahte bölgenin içine (15 piksel payla) düşerse "isabet" sayılır. `rastgele_beklenen` sütunu, rastgele bir haritanın beklenen isabet oranıdır; bu taban çizgisiyle karşılaştırın. Canva setinde piksel isabetinin düşük çıkması beklenir, çünkü orada piksel izi yok.

---

## 2. Kaggle hazırlığı (bir kez)

### 2.1 Veri setleri (hepsi Private)

| Kaggle veri seti | Yerel kaynak | Not |
|---|---|---|
| `6-synthetic-tr-en-v4` | `data/6_synthetic_tr_en_v4` | Zaten var |
| `8-real-forged-v2` | `data/8_real_forged_v2` | Zaten var |
| `stagea-best-weight` | Stage A `best.pth` | Zaten var |
| **`9-human-forged`** (yeni) | `data/9_human_forged` klasörü (images, masks, metadata.csv; `review/` gerekmez) | İnsan testi Kaggle GPU'sunda çalışsın diye |
| **`stagee-v2`** (yeni) | `checkpoints/stageE_v2/best.pth` + `calibration.json` | DocTamper benchmark'ı ve karşılaştırma için |
| `8-real-forged-v3` (sonra, bkz. bölüm 4) | `data/8_real_forged_v3` | Yeni dekontlar eklenince |

Yükleme adımları: Kaggle → **Datasets → New Dataset** → klasörü sürükleyin → başlığı yazın → **Private** → Create. Kaggle klasörleri iç içe açabilir (`.../8-real-forged-v2/8_real_forged_v2`); 2. hücre klasörü adıyla aradığı için sorun olmaz.

### 2.2 Notebook
- **Settings:** Accelerator GPU (P100 ya da T4), Internet **On**, Persistence kapalı.
- **Add Input:** Yukarıdaki veri setleri. DocTamper benchmark'ı için ayrıca `doctamper` veri setini ekleyin; Stage A'yı eğittiğiniz veri seti.

### 2.3 Her deneyi şöyle başlatın (ÖNEMLİ)
1. 4. hücredeki `EXPERIMENT` değişkenini deneyin adına ayarlayın.
2. **Save Version → Save & Run All (Commit) → Save**. Sekmeyi kapatabilirsiniz.
3. Bitince versiyonun **Output** sekmesinden `runs/<deney>.zip` dosyasını indirin.

Etkileşimli oturumda çalıştırmayın: tarayıcı boşta kalınca oturum kapanır ve çıktılar silinir.

Süre ve kota: EfficientNet-B4 ile 15 epoch yaklaşık 5 saat, değerlendirme yaklaşık 20–30 dakika sürer. ResNet-34 ve MobileNet daha hızlıdır. Kaggle'ın haftalık GPU kotası yaklaşık 30 saat, yani haftada 4–5 deney. Tek bir commit en fazla 12 saat sürebildiği için her versiyonda **tek deney** çalıştırın.

---

## 3. Kaggle notebook hücreleri

**Hücre 1 — kurulum**
```python
%cd /kaggle/working
!rm -rf document_forensics
!git clone --depth 1 https://github.com/iremgok/document_forensics.git
%cd /kaggle/working/document_forensics
!pip install -q segmentation-models-pytorch pymupdf
!git log -1 --oneline
```

**Hücre 2 — veri bağlantıları** (klasörleri adıyla bulur, `data_v2` altına bağlar)
```python
import glob, os
from pathlib import Path

def find_dir(name):
    for depth in range(1, 6):
        hits = [p for p in glob.glob("/kaggle/input/" + "*/" * depth + name) if os.path.isdir(p)]
        if hits:
            return hits[0]
    return None

REAL = "8_real_forged_v2"          # yeni dekontlar eklenince: "8_real_forged_v3"
DATA = Path("/kaggle/working/data_v2"); DATA.mkdir(exist_ok=True)
for name in ["6_synthetic_tr_en_v4", REAL]:
    src = find_dir(name); assert src, f"{name} bulunamadı: Add Input'u kontrol edin"
    if not (DATA / name).exists():
        os.symlink(src, DATA / name)
    print(name, "->", src, len(os.listdir(Path(src) / "images")), "görüntü")

# İnsan testi: human_test.csv yolları 'data/9_human_forged/...' → repo içindeki data/ altına bağla
human = find_dir("9_human_forged")
if human is None:  # klasörün içeriği doğrudan yüklendiyse: metadata.csv'si olan '9-human-forged' klasörü
    hits = glob.glob("/kaggle/input/**/9-human-forged/**/metadata.csv", recursive=True)
    human = str(Path(hits[0]).parent) if hits else None
Path("data").mkdir(exist_ok=True)
if human and not Path("data/9_human_forged").exists():
    os.symlink(human, "data/9_human_forged")
print("insan testi:", human)

STAGEA = (glob.glob("/kaggle/input/**/stagea-best-weight/**/best.pth", recursive=True)
          or glob.glob("/kaggle/input/*/*/stagea-best-weight/best.pth"))[0]
print("Stage A:", STAGEA)
```

**Hücre 3 — deney fonksiyonu** (eğit → val'de kalibre et → iç test → insan testi → karmaşıklık → zip)
```python
import pandas as pd
from pathlib import Path
ip = get_ipython()

d = pd.read_csv("results/protocol/human_test.csv", keep_default_na=False)
for c in ("image_path", "mask_path"):
    d[c] = d[c].str.replace("\\", "/", regex=False)
d.to_csv("/kaggle/working/human_test_posix.csv", index=False)

def sh(cmd):
    print("\n$", cmd, flush=True)
    ip.system(cmd)

def experiment(name, extra, epochs=15, explain=False):
    out = f"/kaggle/working/runs/{name}"
    sh(f"python train.py --stage stageE --data-root /kaggle/working/data_v2 --run-dir {out} "
       f"--epochs {epochs} --batch-size 8 --num-workers 4 {extra}")
    assert Path(out, "best.pth").exists(), "Eğitim başarısız: logu kontrol edin"
    sh(f"python evaluate.py --checkpoint {out}/best.pth --splits {out}/splits.csv --sets test "
       f"--target-fpr 0.02 --data-root /kaggle/working/data_v2 --error-maps 3 --out {out}/eval_test")
    if Path("data/9_human_forged").exists():
        sh(f"python evaluate.py --checkpoint {out}/best.pth --splits /kaggle/working/human_test_posix.csv "
           f"--sets test --from-calibration --error-maps 5 --out {out}/eval_human")
    sh(f"python tools/model_complexity.py --checkpoint '{name}={out}/best.pth' --out {out}/complexity")
    if explain:
        sh(f"python tools/explain_eval.py --checkpoint {out}/best.pth --splits {out}/splits.csv --sets test "
           f"--sources real_forged synthetic --max-per-source 40 --out {out}/explain")
    sh(f"cd /kaggle/working/runs && zip -qr {name}.zip {name} -x '{name}/last.pth' '{name}/tensorboard/*'")
    print("Bitti:", f"/kaggle/working/runs/{name}.zip")
```

**Hücre 4 — hangi deney?** (her Save Version'da yalnızca `EXPERIMENT` değişir)
```python
EXPERIMENTS = {
    # Mimari karşılaştırması + transfer öğrenme ablasyonu: hepsi yalnızca ImageNet'ten başlar (adil)
    "E1_b4_imagenet":    '--init ""',
    "E2_resnet34":       '--encoder resnet34 --init ""',
    "E3_mobilenetv2":    '--encoder mobilenet_v2 --init ""',
    # E1 val'de v2'yi geçti (0.837 > 0.800) → bundan sonraki deneylerin tabanı ImageNet başlangıcı.
    # SRM ablasyonu: E1 ile aynı başlangıç, yalnızca RGB
    "E4_b4_rgb_only":    '--streams rgb --init ""',
    # Görülmemiş kuruma genelleme: Garanti'nin tüm belgeleri test
    "E5_holdout_garanti": '--init "" --holdout-issuers garanti',
    # Seed tekrarı (E1 ile): aynı test kümesi (split-seed 42), farklı eğitim rastgeleliği
    "E6_seed2":          '--init "" --seed 2 --split-seed 42',
    "E7_seed3":          '--init "" --seed 3 --split-seed 42',
    # Yeni dekontlarla son model (REAL = "8_real_forged_v3" yapın)
    "V3":                '--init ""',
    "V4":                '--init ""',   # REAL = "8_real_forged_v4"
    "V5":                '--init ""',   # REAL = "8_real_forged_v5" (v4 + insan yapımı Garanti sahteleri)
}
EXPERIMENT = "E1_b4_imagenet"
experiment(EXPERIMENT, EXPERIMENTS[EXPERIMENT], explain=EXPERIMENT in ("V3",))
```

**(İsteğe bağlı) Hücre 5 — DocTamper benchmark'ı** (Stage A ve v2, DocTamper'ın resmi test kümelerinde)

`stagee-v2` ve `doctamper` veri setlerini ekleyin. Bu hücreyi tek başına bir versiyonda çalıştırmak için Hücre 4'ü yoruma alın.
```python
import glob, os
from pathlib import Path
DOCT = Path("/kaggle/working/data_doct"); DOCT.mkdir(exist_ok=True)
for setname in ["DocTamperV1-TestingSet", "DocTamperV1-FCD", "DocTamperV1-SCD"]:
    src = find_dir(setname)
    print(setname, "->", src)
    if src and not (DOCT / setname).exists():
        os.symlink(src, DOCT / setname)
V2 = glob.glob("/kaggle/input/**/stagee-v2/**/best.pth", recursive=True)[0]
# Protokol, referans splits'in test/val satırlarını da alır; DocTamper dışındakileri ayıklıyoruz.
pd.DataFrame(columns=["image_path","mask_path","label","group_id","source","lang","doc_type","tamper_type","split"]
             ).to_csv("/kaggle/working/empty_splits.csv", index=False)
sh("python tools/build_test_protocol.py --from-splits /kaggle/working/empty_splits.csv "
   "--data-root /kaggle/working/data_doct --doctamper-per-set 1000 --out /kaggle/working/doct_protocol.csv")
p = pd.read_csv("/kaggle/working/doct_protocol.csv", keep_default_na=False)
p[p.source.str.startswith("doctamper_")].to_csv("/kaggle/working/doct_test.csv", index=False)
for name, ck in [("stageA", STAGEA), ("stageE_v2", V2)]:
    sh(f"python evaluate.py --checkpoint {ck} --splits /kaggle/working/doct_test.csv --sets test "
       f"--from-calibration --bootstrap 500 --out /kaggle/working/runs/doctamper_{name}")
sh("cd /kaggle/working/runs && zip -qr doctamper.zip doctamper_*")
```
Stage A'nın kalibrasyon dosyası yoksa karar metrikleri "kalibre edilmemiş" olarak işaretlenir. Bu durumda yalnızca AUC'yi karşılaştırın; AUC eşikten bağımsızdır. Hata alırsanız çıktıyı olduğu gibi getirin.

---

## 4. Yeni dekontlar

### 4.1 Nereye konur
- **Yeni bir banka** (örneğin Akbank) için yeni bir klasör açın, ama v2 kaynağına dokunmayın: `data/7_yeni_originals/akbank/` (PDF veya PNG).
- **Mevcut bir bankanın yeni belgeleri:** `data/7_yeni_originals/garanti/` gibi. Klasör adı kurum adıdır. Dosya adları `7_real_originals` içindekilerle aynı olmamalı.
- **Kesinlikle eklenmeyecekler:** İnsan testindeki 46 İş Bankası belgesi (`data/9_human_raw`). Bunlar test kümesi.

### 4.2 Sahte varyantları üretme ve birleştirme (yerelde)
```bash
python -m src.forge_real --src data/7_yeni_originals --out data/8_real_forged_yeni --variants 5
```
```bash
python tools/audit_acquisition.py --metadata data/8_real_forged_yeni/metadata.csv --src data/7_yeni_originals --out results/audit_yeni.csv
```
```bash
python tools/merge_forged.py --base data/8_real_forged_v2 --add data/8_real_forged_yeni --out data/8_real_forged_v3
```
- `forge_real` yalnızca yeni klasörde çalışır, böylece v2'deki belgelerin sahteleri değişmez.
- `merge_forged.py` aynı belge iki kez eklenirse durur ve kaynak klasörlerin üzerine yazmaz.
- `audit_acquisition` raporunda tutarsızlık 0 olmalı (v2'de 0'dı).

### 4.3 "Önce" testi: yeni bankayı hiç görmemiş v2 (domain shift kanıtı)
```bash
python tools/issuer_test_set.py --from-metadata data/8_real_forged_yeni --issuers akbank --out results/protocol/akbank_tum.csv
```
```bash
python evaluate.py --checkpoint checkpoints/stageE_v2/best.pth --splits results/protocol/akbank_tum.csv --sets test --from-calibration --bootstrap 1000 --error-maps 5 --out results/stageE_v2_akbank
```

### 4.4 Kaggle'da V3
1. `data/8_real_forged_v3` klasörünü `8-real-forged-v3` adıyla yeni bir Private veri seti olarak yükleyin.
2. Hücre 2'de `REAL = "8_real_forged_v3"` yapın.
3. Hücre 4'te `EXPERIMENT = "V3"` seçin ve **Save & Run All** ile başlatın.

Not: Veri değiştiği için V3'ün test bölmesi v2'ninkinden farklı olur. Bu yüzden v2 ile V3'ü yalnızca hiçbirinin eğitimde görmediği kümelerde karşılaştırın: insan testi, AIForge ve aşağıdaki "sonra" listesi.

### 4.5 "Sonra" testi: aynı yeni banka belgelerinde v2 ve V3
```bash
python tools/issuer_test_set.py --from-splits checkpoints/V3/splits.csv --issuers akbank --out results/protocol/akbank_test.csv
```
```bash
python evaluate.py --checkpoint checkpoints/stageE_v2/best.pth --splits results/protocol/akbank_test.csv --sets test --from-calibration --out results/akbank_v2
```
```bash
python evaluate.py --checkpoint checkpoints/V3/best.pth --splits results/protocol/akbank_test.csv --sets test --from-calibration --out results/akbank_v3
```
```bash
python tools/make_figures.py --eval "v2 (bankayı görmedi)=results/akbank_v2" --eval "V3 (bankayla eğitildi)=results/akbank_v3" --out results/figures_akbank
```
`akbank_test.csv` yalnızca V3'ün test kümesindeki belgeleri içerir: V3 bunları eğitimde görmedi, v2 ise bankayı hiç görmedi. Bu "domain uyarlaması" grafiği, İş Bankası'nda v1'den v2'ye gördüğünüz düzelmenin ikinci kanıtı olur.

---

### 4.6 İkinci yeni grup (İş + Garanti) → v4
v3 Kaggle'da hiç eğitilmediyse doğrudan v4'e geçin; v3 klasörü silinmez, yalnızca kullanılmaz.
```bash
python tools/check_duplicates.py --new data/7_yeni2_originals --against data/7_real_originals data/7_yeni_originals data/9_human_raw
```
```bash
python -m src.forge_real --src data/7_yeni2_originals --out data/8_real_forged_yeni2 --variants 5
```
```bash
python tools/audit_acquisition.py --metadata data/8_real_forged_yeni2/metadata.csv --src data/7_yeni2_originals --out results/audit_yeni2.csv
```
```bash
python tools/merge_forged.py --base data/8_real_forged_v2 --add data/8_real_forged_yeni data/8_real_forged_yeni2 --out data/8_real_forged_v4
```
Kaggle: `8-real-forged-v4` (Private) → Hücre 2'de `REAL = "8_real_forged_v4"` → `EXPERIMENT = "V4"`.

### 4.7 İnsan yapımı Garanti sahteleri (beyaz katman + yazı) → v5
Klasör: `data/9_human_raw_garanti/orijinaller/` ve `data/9_human_raw_garanti/sahteler/`. Dosya adlarının eşleşmesi
gerekmez; eşler metin (PDF) ya da görüntü benzerliğiyle bulunur. Eğitimde zaten olan bir dekontun sahtesi o
belgenin grubuna girer (sızıntı olmaz).
```bash
python tools/make_pairs.py --raw data/9_human_raw_garanti --doc-type garanti --channel beyaz_katman
```
```bash
python tools/make_human_masks.py --pairs data/9_human_raw_garanti/pairs.csv --out data/9_human_garanti
```
```bash
python tools/human_to_forged.py --human data/9_human_garanti --raw data/9_human_raw_garanti --issuer garanti --existing data/7_real_originals data/7_yeni_originals data/7_yeni2_originals --out data/8_human_garanti
```
```bash
python tools/merge_forged.py --base data/8_real_forged_v4 --add data/8_human_garanti --out data/8_real_forged_v5 --allow-existing-groups
```
Kaggle: `8-real-forged-v5` (Private) → Hücre 2'de `REAL = "8_real_forged_v5"` → `EXPERIMENT = "V5"`.

## 5. İndirilen sonuçlar yerelde

`E1_b4_imagenet.zip` dosyasını `checkpoints/` altına açın; `checkpoints/E1_b4_imagenet/` klasörü oluşur. İçinde `best.pth`, `calibration.json`, `history.csv`, `eval_test/`, `eval_human/` ve `complexity.csv` bulunur.

```bash
# Mimari karşılaştırması (E1–E3 aynı bölme, aynı epoch, ImageNet başlangıcı)
python tools/compare_models.py --run "EfficientNet-B4=checkpoints/E1_b4_imagenet/eval_test" --run "ResNet-34=checkpoints/E2_resnet34/eval_test" --run "MobileNetV2=checkpoints/E3_mobilenetv2/eval_test" --out results/karsilastirma_mimari

# Ablasyon: transfer öğrenme (E1 ↔ v2) ve SRM (E4 ↔ v2) — v2 ile aynı test bölmesi
python tools/compare_models.py --run "v2 (DocTamper + RGB+SRM)=results/stageE_v2" --run "DocTamper ön eğitimi yok=checkpoints/E1_b4_imagenet/eval_test" --run "SRM yok (yalnız RGB)=checkpoints/E4_b4_rgb_only/eval_test" --out results/karsilastirma_ablasyon

# Öğrenme eğrileri yan yana
python tools/plot_history.py --run "B4=checkpoints/E1_b4_imagenet" --run "ResNet-34=checkpoints/E2_resnet34" --run "MobileNetV2=checkpoints/E3_mobilenetv2" --monitor val/decision_tpr_at_fpr02 --out results/figures/learning_curves_mimari.png

# Karışıklık matrisi / ROC / domain shift, her model için
python tools/make_figures.py --eval "B4=checkpoints/E1_b4_imagenet/eval_test" --eval "B4=checkpoints/E1_b4_imagenet/eval_human" --eval "ResNet-34=checkpoints/E2_resnet34/eval_test" --eval "ResNet-34=checkpoints/E2_resnet34/eval_human" --eval "MobileNetV2=checkpoints/E3_mobilenetv2/eval_test" --eval "MobileNetV2=checkpoints/E3_mobilenetv2/eval_human" --out results/figures_mimari
```
**Seed tekrarı (v2, E6, E7):** Aynı test kümesinde üç sonuç elde edilir. Her metrik için ortalama ± standart sapma verin. Bu, "tek seed" sınırlılığını kapatır.

**Kurum dışarıda bırakma (E5):** `eval_test/breakdown_test_real_forged.csv` dosyasındaki `kurum = garanti` satırına bakın; model Garanti'yi hiç görmedi. Aynı satırı v2'nin (Garanti'yi görmüş) değeriyle karşılaştırın.

---

## 6. Sunum grafikleri: hangi dosya nerede

| Sunumdaki soru | Grafik / tablo |
|---|---|
| Veri, bölme, sızıntı | Tablo 1–2 (rapordan) + akış şeması |
| Öğrenme eğrileri, overfitting | `learning_curves_v2.png`, `learning_curves_mimari.png` |
| Karışıklık matrisi, accuracy, macro F1 | `confusion_*.png`, `metrics.md` |
| ROC / AUC | `roc_*.png` |
| Domain shift | `domain_shift.png` (+ yeni banka önce/sonra) |
| Mimari karşılaştırması ve karmaşıklık | `karsilastirma_mimari.md` + `complexity.csv` |
| Ablasyon (transfer öğrenme, SRM) | `karsilastirma_ablasyon.md` |
| Grad-CAM, pointing game | `explain_*/panels_*.png`, `pointing_summary.md` |
| Kalibrasyon | `reliability_*.png` |
| Hata analizi | `channel_test_human_forged.png`, `tamper_*.png`, `error_maps/` |
| Benchmark | DocTamper (hücre 5), AIForge-Doc, (varsa) TruFor |
| Seed / kurum bazlı doğrulama | E5–E7 tablosu |
