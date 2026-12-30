# Proje Planı: Forecast, Then Route

İstanbul için ertesi günün saatlik trafik hızlarını derin öğrenmeyle tahmin edip, o güne zamana bağlı rota planlıyoruz. Modelleri iki şeyle ölçüyoruz: tahmin hatası (MAE) ve rota regret'i, yani tahminle çizilen rotanın gerçek trafikte ne kadar fazladan süre kaybettirdiği.

- **A = Muhammed İkbal Ceyhan:** veri, baseline'lar, LSTM ve Graph WaveNet
- **B = Özkan Damdelen:** hücre–yol eşleme, zamana bağlı A*, regret hattı, demo

Teknik kurallar `CLAUDE.md` dosyasında, her faz için hazır promptlar `PROMPTS.md` dosyasında.

## Takvim

Öneride verdiğimiz yol haritasının yaklaşık iki hafta gerisindeyiz, bu yüzden takvim sıkıştırıldı. Sunumun son derste olduğunu varsayıp 21 Aralık'a göre kurdum. Son ders tarihi kesinleşince tarihleri kaydırın.

| Faz | Tarih | İş | Sorumlu |
|---|---|---|---|
| 0 | 29–30 Kas | Kurulum, repo, GPU testi | Özkan |
| 1 | 30 Kas–3 Ara | Veri indirme, temizleme, hücre seçimi, tensörler | A (Özkan Claude ile başlatır) |
| 2 | 3–5 Ara | Baseline'lar ve tahmin değerlendirmesi | A |
| 3 | 3–9 Ara | OSM ağı, hücre–kenar eşleme, zamana bağlı A*, regret | B |
| 4 | 6–12 Ara | LSTM ve Graph WaveNet eğitimi | A |
| 5 | 12–17 Ara | Regret deneyleri, ablation'lar, figürler, demo | A+B |
| 6 | 18–21 Ara | Sunum | A+B |
| 7 | Final sonrası | 4 sayfalık IEEE makale ve kod | A+B |

Faz 2–3 ve Faz 3–4 paralel yürür. Faz 3'ün ilk iş günü sadece OSM ağına ve hücre listesine ihtiyaç duyar, model beklemez.

---

## Faz 0: Kurulum (29–30 Kasım)

**Hedef:** Bilgisayar hazır, repo açık, GPU PyTorch'ta çalışıyor.

- [x] `kurulum/setup_windows.ps1` çalıştı: Git, Python 3.12, VS Code, GitHub CLI ve Claude Code eklentisi kurulu (betiğin adımları elle yapıldı: Git 2.56.1, Python 3.12.10, gh 2.106.0, VS Code 1.148.0 + Python/Jupyter eklentileri)
- [x] NVIDIA sürücüsü kurulu, `nvidia-smi` RTX 5060'ı gösteriyor (sürücü 621.40)
- [x] `scripts/setup_venv.ps1` çalıştı: `.venv`, PyTorch CUDA 12.8+ sürümü ve `requirements.txt` kurulu (torch 2.11.0+cu128)
- [x] `python scripts/check_env.py` hepsi OK diyor (GPU yeteneği 12.0, matris çarpımı GPU'da çalışıyor)
- [x] `src/ftr/` alt paketleri (data, models, routing, viz) ve `pytest` ile çalışan bir smoke test
- [ ] Git kullanıcı adı/e-posta ayarlı, GitHub'da private repo açıldı, Muhammed İkbal davet edildi (ad/e-posta ve repo tamam; davet gönderildi: muhammedceyhan, kabul bekleniyor)
- [x] İlk commit (veri ve .venv hariç)

**Kontrol:** `check_env.py` çıktısında hata yok; `git log` ilk commit'i gösteriyor.

## Faz 1: Veri (30 Kasım–3 Aralık)

**Hedef:** Seçilmiş bölge için temiz, saatlik, model girdisine hazır veri.

- [x] İBB CKAN API'den kaynak listesi alındı; Haziran 2021–Ocak 2025 arası aylık CSV'ler `data/raw/` altına indi (44 dosya, 5,02 GB; portal engellemedi)
- [x] CSV → parquet (tip dönüşümleri, Şubat 2024'teki çift alt çizgili dosya adı, saat dilimi kontrolü)
- [x] Keşif analizi (EDA): hücre sayısı, aylara göre doluluk, araç sayısı dağılımı, 08:00 ve 18:00 civarında hız düşüşü var mı (saat dilimi testi: yerel saat, dip 18:00)
- [x] Bölge seçimi: doluluğu %95'in üstünde olan, birbirine bağlı 300–800 hücrelik çekirdek bölge (Avrupa yakası merkezi ile başla, config'te bbox) → 516 hücre
- [x] Open-Meteo saatlik hava verisi indirildi (2021-06 → 2025-01)
- [x] Tatil takvimi: resmi + dini bayramlar + arife bayrağı; 2021–2025 bayram tarihleri elle kontrol edildi
- [x] Çıktı tensörleri: hız `[T, N]`, araç sayısı `[T, N]`, maske `[T, N]`, global özellikler `[T, F]`, komşuluk matrisi `[N, N]`, hücre tablosu
- [x] `torch` Dataset: τ = 00:00 için girdi 168 saat, hedef [τ+24, τ+48); eğitimde her saat τ olabilir
- [x] Testler: geohash komşuları, sızıntı (leakage) testi (girdide τ sonrası veri yok)

**Kontrol:** `docs/LOG.md`'ye hücre sayısı, doluluk oranı, eğitim/doğrulama/test örnek sayısı ve bir hız ısı haritası figürü yazıldı.

## Faz 2: Baseline'lar ve tahmin değerlendirmesi (3–5 Aralık)

**Hedef:** DL modellerinin geçmesi gereken çıta belli.

- [x] Serbest akış (gece 02–05 arası hızların 85. yüzdeliği)
- [x] Tarihsel ortalama (hücre × haftanın günü × saat; tatil günleri pazar profili)
- [x] Mevsimsel naive (bir hafta önceki aynı saat)
- [x] Grafsız LightGBM (gecikmeler, takvim, hava, hücre istatistikleri)
- [x] `forecast_eval.py`: MAE, RMSE, MAPE; genel, tepe saatler (07–10, 17–20) ve tatil günleri ayrı
- [x] Sonuç tablosu `outputs/metrics/forecast_baselines.csv`

**Kontrol:** Tarihsel ortalama serbest akıştan iyi çıkmalı. Çıkmazsa veri hattında hata vardır, Faz 4'e geçilmez.

## Faz 3: Rota hattı (3–9 Aralık), Özkan

**Hedef:** Herhangi bir hız tahminini alıp rota çizen ve regret hesaplayan hat.

- [x] OSMnx ile bölgenin sürüş ağı (+1 km tampon), en büyük güçlü bağlı bileşen, OSM serbest akış hızları, önbellek (Metrobüs şeridi `busway` çıkarıldı)
- [x] Kenar → hücre eşleme: kenar boyunca 25 m'de bir nokta, geohash-6, uzunluk payı (paylar toplamı 1)
- [x] Kenar hız tablosu `[E, 24]`: "oran" yöntemi (OSM serbest akış × hücre hızı / hücre serbest akış), ablation için ham hücre hızı
- [x] FIFO adım-hız modeliyle kenar geçiş süresi (saat sınırını geçebilir)
- [x] NumPy/CSR üzerinde zamana bağlı A* (heapq); sezgisel = kuş uçuşu / ağdaki en yüksek hız
- [x] Regret: 1.000 rastgele başlangıç–varış çifti (≥ 3 km), kalkış 06–22, her yöntemin rotası gerçek hızlarla yeniden zamanlanır; oracle = gerçek hızla çizilen rota
- [x] Metrikler: ortalama regret, p90, sıfır regret oranı, ETA hatası
- [x] Testler: sabit hızda TD-A* = Dijkstra, saat sınırı geçişi, regret ≥ 0
- [x] Önce baseline'larla (serbest akış, tarihsel ortalama) tam çalışır hale getir

**Kontrol:** 1.000 sorgu × 3 yöntem 15 dakikanın altında bitiyor; tarihsel ortalamanın regret'i serbest akıştan düşük.

## Faz 4: DL modelleri (6–12 Aralık)

**Hedef:** LSTM ve Graph WaveNet eğitilmiş, baseline'larla aynı tabloda.

- [x] Ortak eğitici: maskeli MAE, AdamW, karışık hassasiyet (AMP), erken durdurma, TensorBoard ya da CSV log, en iyi checkpoint
- [x] Grafsız LSTM (hücreler arasında paylaşılan kodlayıcı + takvim/hava → 24 saat çıktı)
- [x] Graph WaveNet (genişletilmiş nedensel TCN + difüzyon GCN, geohash komşuluk + öğrenilen komşuluk)
- [x] 8 GB'a sığma testi: N=500, batch 16 ile bellek ölçümü; sığmazsa batch ya da N düşür (N=516: GWNet 6,4 GB, LSTM 7,2 GB → hücre alt-örneklemesiyle küçüldü)
- [x] Kısa deneme (1–2 epoch) → tam eğitim (izin alarak)
- [x] Doğrulamada küçük hiperparametre taraması (öğrenme oranı, gizli boyut), en fazla 4–6 koşu (LSTM'de 6 koşu; doğrulama seçimi teste taşınmıyor, ana model varsayılan ayarda kaldı)
- [x] Test sonuçları `outputs/metrics/forecast_all.csv`

**Kontrol:** En az bir DL modeli tarihsel ortalamayı test MAE'de geçiyor. Geçemiyorsa bu da bir sonuçtur, ama nedenini (veri azlığı, gürültü) analiz et.

## Faz 5: Deneyler, ablation, figürler, demo (12–17 Aralık)

- [x] Tüm yöntemlerle regret deneyi (Ocak 2025, 1 Ocak ayrı raporlanır)
- [x] Ablation'lar: tatil özelliği yok, hava yok, graf yok (Graph WaveNet birim matrisle), 1 ve 7 gün ufuk, oran yerine ham hücre hızı (tatil/hava/ufuk LSTM'de, graf ve ham hız GWNet'te)
- [x] Figürler: hücre haritası, saatlik hız profili (gerçek ve tahmin), MAE–saat grafiği, regret dağılımı (kutu ya da CDF), örnek rota haritası (+ yöntem şeması, MAE–ETA–regret nokta grafiği)
- [x] Demo: folium HTML (başlangıç–varış ve kalkış saati seç; tarihsel ortalama, Graph WaveNet ve oracle rotası süreleriyle). Zaman kalırsa Streamlit (Streamlit yapılmadı)
- [x] `scripts/run_all.ps1` her şeyi baştan üretiyor (`-SkipDownload -SkipTraining` ile 21 dk'da hatasız doğrulandı)

**Kontrol:** Her ablation için tek satırlık sonuç `docs/LOG.md`'de.

## Faz 6: Sunum (18–21 Aralık)

- [ ] 6–8 slayt: problem, veri, yöntem (şema), baseline'lara karşı sonuçlar, regret, demo, kalan işler (7 slaytlık anlatım planı, figürleri ve yöntem şeması hazır: `docs/sunum_plani.md`; slaytların kendisi yapılacak)
- [ ] Canlı demo yedeği olarak ekran kaydı (adımlar `docs/sunum_plani.md`'de; kaydı sunum bilgisayarında alınacak)

## Faz 7: Makale ve kod (final sonrası)

Hocanın istediği bölümler: Abstract, Introduction (katkılar listesi), Related Work, Data, Method, Experiments (baseline'a karşı, en az bir ablation, tablolar ve figürler), Discussion and Limitations, Conclusion.

- [x] IEEE konferans şablonu (LaTeX), şablon örnek metinleri tamamen silinmiş (`paper/main.tex`, IEEEtran sınıfıyla sıfırdan yazıldı; sayılar `python -m ftr.paper` ile CSV'lerden)
- [x] 4 sayfa (Tectonic ile derlendi: 4 sayfa, taşma yok)
- [x] Repo linki; README'de veriyi indirme ve sonuçları üretme adımları
- [x] Teslim kurallarına (29 Aralık 2026) göre makale güncellendi: abstract'ın ilk cümlesinde video linki yeri, `hyperref`, 4 sayfa, dosya adı `scripts/make_submission.py` ile
- [ ] En fazla 5 dakikalık video YouTube'da (Public ya da Unlisted), linki makalede (`docs/teslim_rehberi.md`)
- [ ] Repo public
- [ ] İkimiz de makaleyi okuyup onayladık
- [ ] `make_submission.py` "READY" dedi, PDF yüklendi

## Bilinen riskler

| Risk | Önlem |
|---|---|
| İBB portalı scripti engeller | CSV'leri tarayıcıdan elle indir |
| Hücre hızı otoyol ve ara sokağı karıştırıyor | Oran yöntemi; ham hız ablation olarak; sınırlılık olarak yaz |
| Graf fayda sağlamaz | Ana iddia gün öncesi ufuk ve takvim; sonucu dürüstçe raporla |
| 8 GB VRAM yetmez | Daha az hücre, AMP, daha küçük batch, Colab |
| Rota hattı yavaş | CSR + heapq; olmazsa 20 sabit ana güzergâh |
| Veri 2025 Ocak'ta bitiyor | "Yarın" Ocak 2025 üzerinden simüle; makalede belirt |
| Takvim kayar | Faz 5'teki Streamlit ve 7 gün ufuk ilk kesilecekler |
