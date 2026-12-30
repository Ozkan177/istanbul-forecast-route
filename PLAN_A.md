# Plan A: Muhammed İkbal için başlangıç ve görevler

Bu dosya, repoyu kendi bilgisayarına klonlayıp A rolünü (veri, baseline'lar, LSTM ve
Graph WaveNet) üstlenmen için hazırlandı. Kurallar `CLAUDE.md`'de, genel iş planı ve
işaretli kutular `PLAN.md`'de, bütün sonuçlar `docs/LOG.md`'de. Claude Code'a yapıştıracağın
promptlar `PROMPTS_A.md`'de.

## 1. Neredeyiz (30 Kasım 2026)

Faz 0–7'nin kodu yazıldı, deneyler koşuldu ve 4 sayfalık makale taslağı hazır. Senin
sorumlu olduğun kısımlar da dahil her şey Özkan'ın bilgisayarında çalıştı; şimdi senin
işin bunu kendi makinende **bağımsız olarak yeniden üretmek**, kodu **sahiplenmek** ve
sunum ile makaleyi birlikte bitirmek.

| Faz | Durum | Ana sonuç |
|---|---|---|
| 0 Kurulum | ✅ | Python 3.12, PyTorch 2.11 + CUDA 12.8, 45 test geçiyor |
| 1 Veri | ✅ | 44 aylık İBB dosyası (2021-06 → 2025-01, 5 GB), 516 hücrelik çekirdek bölge, tensör 32.184 saat × 516 hücre |
| 2 Baseline'lar | ✅ | Test MAE: serbest akış 12,78; mevsimsel naive 3,41; tarihsel ort. 2,81; LightGBM **2,47** km/h |
| 3 Rota hattı | ✅ | OSM ağı 60.518 düğüm / 152.140 kenar, TD-A*, 1.000 seferlik regret 4–7 dk'da |
| 4 DL modelleri | ✅ | LSTM 2,53 (3 dk eğitim), Graph WaveNet 2,55 (52 dk); ikisi de tarihsel ortalamayı anlamlı biçimde geçiyor, LightGBM'i geçemiyor |
| 5 Deneyler | ✅ | Regret: LightGBM 5,9 s, LSTM 6,0, GWNet 6,2, tarihsel ort. 6,6, serbest akış 38,5 s |
| 6 Sunum | 🟡 | Anlatım planı ve figürler hazır (`docs/sunum_plani.md`); slaytlar ve ekran kaydı yapılacak |
| 7 Makale | 🟡 | `paper/main.pdf` taslak, 4 sayfa; ikimizin okuyup onaylaması gerekiyor |

**Ana bulgular** (makalenin hikâyesi):
- Öğrenen modeller tahmin hatasını ve varış süresi (ETA) hatasını anlamlı biçimde düşürüyor,
  ama rota regret'ini düşürmüyor: rota seçimi ancak büyük hatalarda bozuluyor.
- Tatil bilgisi asıl tatil gününde işe yarıyor (tatil olmadan 1 Ocak MAE'si 3,11 → 5,77; regret artışının %76'sı o günden).
  Hava bilgisi regret'i az ama anlamlı azaltıyor (1,2 s).
- Graf işe yaramıyor: Graph WaveNet grafsız daha iyi (2,55 → 2,49).
- Ayrıntılar ve bütün sayılar: `docs/LOG.md`.

## 2. Kurulum (ilk gün)

1. GitHub'dan gelen daveti kabul et (`Ozkan177/istanbul-forecast-route`, yazma yetkisi).
2. Repoyu **OneDrive ile senkronlanmayan** bir klasöre klonla (veri ~5 GB, `.venv` ~5 GB):
   ```powershell
   git clone https://github.com/Ozkan177/istanbul-forecast-route.git D:\projeler\istanbul-forecast-route
   ```
3. VS Code'da klasörü aç, Claude Code panelinde `PROMPTS_A.md`'deki **Prompt A0**'ı yapıştır.
   Eksik programları (Git, Python 3.12, GitHub CLI) Claude önerir, sen onaylarsın.

**Dikkat:** `CLAUDE.md`'deki "Machine" bölümü Özkan'ın bilgisayarını (RTX 5060, 8 GB)
anlatıyor. Senin ekran kartın farklıysa Claude önce onu ölçmeli; batch boyutu, CUDA sürümü
ve eğitim süresi tahminleri ona göre değişir. NVIDIA GPU yoksa DL eğitimini Colab'da yap ya
da Özkan'dan checkpoint iste.

## 3. Çalışma kuralları

- **Doğrudan `main`'e push etme.** Her iş için dal aç (`a/kurulum`, `a/yeniden-uretim`,
  `a/gwnet-ayar` gibi), bitince `gh pr create` ile pull request aç; Özkan gözden geçirip birleştirir.
- `data/`, `.venv/`, `outputs/` (metrik CSV'leri hariç), checkpoint'ler ve 50 MB üstü dosyalar
  asla commit'lenmez (`.gitignore` bunu zaten yapıyor).
- Yeniden üretim koşuları `outputs/metrics/*.csv` dosyalarını değiştirir. Bunları **sadece**
  PR'ın konusu sonuçsa commit'le; yoksa farkı PR açıklamasına yaz, dosyaları geri al
  (`git restore outputs/metrics`).
- 30 dakikadan uzun koşulardan önce süre tahmini al ve kendin karar ver. Problem tanımını
  (`CLAUDE.md`'deki "Problem definition") değiştirmeden önce Özkan'la konuş.
- Commit mesajları İngilizce, sade; Claude imzası yok. `docs/LOG.md`'ye yazdığın satırlara
  "(A)" ekle.
- Makaledeki sayılar elle yazılmaz: sonuç değişirse `python -m ftr.paper` çalıştır, sonra
  `paper/` altında derle (Tectonic ya da Overleaf).

## 4. Görevler

Tarihler sunuma (18–21 Aralık) göre önerilen sıradır.

### A0. Kurulum ve ortam testi (30 Kas – 1 Ara)
- [x] Davet kabul edildi, repo klonlandı (OneDrive dışında) — Mac'te `~/DL_Project`, iCloud senkronu dışında
- [x] `scripts\setup_venv.ps1` çalıştı, `scripts\check_env.py` hepsi OK (GPU yeteneği ve bellek not edildi) — Mac'te `scripts/setup_venv.sh`: MacBook Air M2, 16 GB, NVIDIA yok; PyTorch 2.15 MPS ile, önerilen bellek sınırı 11,8 GB
- [x] `pytest` geçiyor (45 test) — 45 passed, GPU testi MPS'te

### A1. Veriyi yeniden üret (1–3 Ara)
- [ ] 44 aylık İBB CSV'si ve hava verisi indi (`ftr.data.download_ibb`, `ftr.data.download_weather`)
- [ ] `ftr.data.build all` çalıştı: 516 hücre, T = 32.184, gözlem oranı %94,3 çıktı
- [ ] `git diff --stat outputs/metrics` ile EDA tablolarının repodakiyle aynı olduğu görüldü

### A2. Baseline'ları yeniden üret (3–4 Ara)
- [ ] `ftr.forecast_eval` çalıştı; `forecast_baselines.csv` repodakiyle karşılaştırıldı
  (serbest akış, tarihsel ortalama ve naive aynı çıkmalı; LightGBM farklı çekirdek sayısında çok küçük fark gösterebilir)

### A3. DL modellerini ve regret'i yeniden üret (4–8 Ara)
- [ ] Süre ölçümü (`ftr.train --time-steps 20`) ve bellek testi (`--mem-test`) senin GPU'nda yapıldı
- [ ] LSTM ve Graph WaveNet eğitildi; test MAE'leri LOG'daki 2,53 ve 2,55'e yakın (±0,05)
- [ ] `ftr.routing.graph`, `ftr.routing.regret`, `ftr.stats` çalıştı; regret tablosu karşılaştırıldı
- [ ] Sonuç PR'ı açıldı: hangi sayılar aynı, hangileri ne kadar farklı

### A4. Kodu sahiplen (A3 ile paralel)
- [ ] `ftr/data/build.py`, `dataset.py`, `models/baselines.py`, `lgbm.py`, `lstm.py`, `gwnet.py`, `train.py` Claude ile birlikte okundu
- [ ] Sunumda sorulabilecek sorulara cevabın var: sızıntı nasıl engelleniyor, tarihsel ortalama önceliği neden, graf neden yardım etmedi

### A5. Sunum (10–17 Ara)
- [ ] `docs/sunum_plani.md`'deki slayt 1–3 (problem, veri, yöntem) hazır
- [ ] Özkan'la prova (8–10 dk)

### A6. Makale (final sonrası)
- [ ] `paper/main.pdf` baştan sona okundu; özellikle Data, Method ve Experiments
- [ ] Bulduğun düzeltmeler PR olarak geldi; `python -m ftr.paper` ve derleme sonrası hâlâ 4 sayfa

### A7. İsteğe bağlı geliştirme (zaman kalırsa, 8–15 Ara)
- [ ] Graph WaveNet küçük ayar taraması (öğrenme oranı, kanal, dropout, öğrenilen komşuluk açık/kapalı); makalede "GWNet ayarlanmadı" sınırlılığı var
- [ ] Sonuç ne çıkarsa çıksın LOG'a yazıldı; makale sayıları `python -m ftr.paper` ile güncellendi

## 5. Bilinen tuzaklar

- İBB portalı betikle indirmeyi engellerse dosyaları tarayıcıdan `data/raw/` altına indir
  (indirici hangi dosyaların eksik olduğunu listeler). Üç dosyada CKAN'daki boyut bilgisi eski,
  indirici bunu uyarı olarak geçer; sorun değil.
- Aralık 2024'te 7 gün veri yok; doğrulama 23 gün. Bu yüzden doğrulama skoru gürültülü.
- Windows'ta LSTM süreçleri kapanırken çöküyordu (0xC0000409); `train.py` bunu çözüyor.
  Yine görürsen çıktılar yazılmış mı diye bak.
- Graph WaveNet RTX 5060'ta batch 16 ile 6,4 GB kullanıyor. Daha az bellekte `--batch-size 8` kullan.
- Bütün hattı tek komutla: `scripts\run_all.ps1` (`-SkipDownload`, `-SkipTraining`,
  `-SkipAblations` seçenekleriyle). Özkan'ın bilgisayarında indirme ve eğitim hariç 21 dk sürdü.
