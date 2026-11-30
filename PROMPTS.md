# Claude Code Promptları

> Faz 0–7 bu promptlarla Özkan'ın bilgisayarında tamamlandı (sonuçlar `docs/LOG.md`'de).
> Muhammed İkbal'in yeniden üretim, kod sahipliği ve kalan işler için promptları `PROMPTS_A.md`'de.

Her fazın başında ilgili promptu VS Code'daki Claude Code paneline yapıştır. Bir faz bitmeden sonrakine geçme. Claude bir şey sorarsa cevapla, uzun bir eğitimi ya da yükleme işini başlatmadan önce senden onay isteyecek.

Promptlar kısa tutuldu, çünkü ayrıntılar `CLAUDE.md` ve `PLAN.md` dosyalarında var ve Claude bunları okuyor.

---

## Prompt 0: Kurulum kontrolü ve proje iskeleti

```
Bu repo Deep Learning ders projemiz. Önce CLAUDE.md ve PLAN.md dosyalarını oku, sonra PLAN.md'deki Faz 0'ı yap.

Bilgisayarı yeni formatladım, eksikler olabilir. Sırayla:
1. Şunların kurulu olup olmadığını ve sürümlerini kontrol et: winget, git, Python 3.12 (py -3.12), VS Code, gh, nvidia-smi (sürücü sürümü ve GPU adı). Eksik olanları winget ile kurmayı öner, ben onaylayınca kur. NVIDIA sürücüsü yoksa ya da çok eskiyse beni nvidia.com'a yönlendir.
2. Python ortamı: scripts/setup_venv.ps1 hazır (.venv, PyTorch CUDA 12.8, requirements.txt, pip install -e .). .venv yoksa ya da eksikse bu betiği çalıştır. PyTorch'un RTX 5060'ı (Blackwell, compute capability 12.0) desteklemesi gerekiyor; cu128 adresi çalışmazsa pytorch.org'daki güncel komutu kontrol et.
3. scripts/check_env.py'yi çalıştır. Hata varsa düzelt ve tekrar çalıştır.
4. pyproject.toml ve src/ftr hazır; CLAUDE.md'deki klasör yapısına göre boş alt paketleri (data, models, routing, viz) ve tests/ altına basit bir smoke test ekle, pytest çalışsın.
5. git init (yoksa), git kullanıcı adı ve e-postamı bana sor, ilk commit'i at. GitHub'da "istanbul-forecast-route" adında private repo açmak için gh auth login adımlarını bana göster, push'tan önce onay iste.

Sonunda neyin kurulu olduğunu, sürümleri ve GPU testinin sonucunu Türkçe kısa bir tabloyla özetle, PLAN.md'deki Faz 0 kutularını işaretle.
```

---

## Prompt 1: Veri hattı

```
PLAN.md Faz 1'i yap. Önce plan modunda planını göster, ben onaylayınca uygula.

Önemli noktalar CLAUDE.md'deki "Data facts" ve "Problem definition" bölümlerinde. Özellikle:
- İBB CKAN API'den kaynak listesini al, config'teki aylar için CSV'leri data/raw/ altına indir. Portal engellerse dur ve elle indirmem gereken dosyaların listesini ver.
- 7 GB'ı tek seferde pandas'a yükleme; polars/pyarrow ile ay ay parquet'e çevir.
- Saat dilimini sabah ve akşam hız düşüşüyle kontrol et ve sonucu bana söyle.
- Çekirdek bölge için %95'in üstünde dolu, birbirine bağlı 300–800 hücre seç; seçilen hücreleri bir haritada göster (outputs/figures).
- Hava ve tatil verisini ekle, bayram tarihlerini benimle kontrol et.
- Tensörleri ve torch Dataset'i kur; leakage testini yaz.

Bitince docs/LOG.md'ye hücre sayısı, doluluk, örnek sayıları yaz ve bana Türkçe özetle.
```

---

## Prompt 2: Baseline'lar

```
PLAN.md Faz 2'yi yap. Dört baseline'ı (serbest akış, tarihsel ortalama, mevsimsel naive, LightGBM) ve forecast_eval.py'yi yaz. Doğrulama ve test (Ocak 2025) için MAE/RMSE/MAPE tablosunu genel, tepe saat ve tatil kırılımlarıyla outputs/metrics/forecast_baselines.csv'ye kaydet. Tarihsel ortalama serbest akıştan iyi değilse dur ve veri hattını birlikte kontrol edelim. Sonuçları Türkçe tabloyla özetle.
```

---

## Prompt 3: Rota hattı (benim kısmım, B)

```
PLAN.md Faz 3'ü yap. Bu benim sorumlu olduğum kısım, kodu anlayabilmem için her modülü yazdıktan sonra 3–4 cümleyle ne yaptığını Türkçe açıkla.

Sıra: routing/graph.py (OSMnx ağı + önbellek) → routing/mapping.py (kenar→hücre payları) → routing/speeds.py (oran yöntemi + ham hız seçeneği) → routing/tdastar.py (FIFO adım-hız, CSR + heapq, admissible sezgisel) → routing/regret.py. Önce testleri yaz (sabit hızda TD-A* = Dijkstra, saat sınırı geçişi, payların toplamı 1, regret ≥ 0).

Hattı önce serbest akış ve tarihsel ortalama ile uçtan uca çalıştır; 1.000 sorgunun süresini ölç. 15 dakikayı geçerse profil çıkar ve hızlandır. Bir örnek rotayı folium haritasında göster.
```

---

## Prompt 4: DL modelleri

```
PLAN.md Faz 4'ü yap. Ortak eğiticiyi (maskeli MAE, AdamW, AMP, erken durdurma, checkpoint) ve iki modeli (grafsız LSTM, Graph WaveNet) yaz.

Önce N hücre ve batch 16 ile 8 GB VRAM'e sığma testini yap, bellek kullanımını bana söyle. Sonra 1–2 epoch'luk kısa deneme yap. Tam eğitimin tahmini süresini söyle ve onayımı bekle. Eğitimden sonra test sonuçlarını baseline'larla aynı tabloya ekle (outputs/metrics/forecast_all.csv) ve Türkçe özetle.
```

---

## Prompt 5: Deneyler, ablation, figürler, demo

```
PLAN.md Faz 5'i yap. Tüm yöntemlerle regret deneyini Ocak 2025 test günlerinde çalıştır (1 Ocak'ı ayrıca raporla). Ablation'ları sırayla koş: tatil yok, hava yok, graf yok, 1 ve 7 gün ufuk, oran yerine ham hız. Her koşudan önce süre tahmini ver.

Makale kalitesinde figürleri üret (PNG 300 dpi + PDF). Folium demo haritasını yap: başlangıç–varış ve kalkış saati için tarihsel ortalama, Graph WaveNet ve oracle rotalarını süreleriyle göstersin. scripts/run_all.ps1'i yaz ve baştan sona çalıştığını doğrula. Sonuçları docs/LOG.md'ye ve bana Türkçe özetle.
```

---

## Prompt 6: Sunum malzemesi

```
Son ders sunumu için malzeme hazırla: docs/LOG.md ve outputs/ altındaki sonuçlardan 6–8 slaytlık bir anlatım planı çıkar (problem, veri, yöntem şeması, baseline'a karşı sonuçlar, regret, demo, kalan işler). Her slayt için başlık, 2–3 madde ve kullanılacak figürün yolunu yaz (docs/sunum_plani.md). Yöntem şemasını ayrı bir figür olarak üret. Demo için yedek ekran kaydı adımlarını yaz.
```

---

## Prompt 7: Makale

```
paper/ klasöründe IEEE konferans şablonuyla (IEEEtran, conference) 4 sayfalık makaleyi yaz. Hocanın istediği bölümler: Abstract, Introduction (katkılar listesi), Related Work, Data, Method, Experiments and Results (baseline'a karşı, en az bir ablation, tablolar ve figürler), Discussion and Limitations, Conclusion, References. docs/proposal/proposal.tex'teki kaynakları temel al, yenilerini eklerken künyeleri doğrula. Şablondaki örnek metinlerin hiçbiri kalmasın. Sayılar sadece outputs/metrics altındaki CSV'lerden gelsin, uydurma sayı olmasın. Derlenip 4 sayfaya sığdığını kontrol et.
```
