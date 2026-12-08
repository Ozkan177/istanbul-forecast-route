# Claude Code promptları: A rolü (Muhammed İkbal)

Her görevin başında ilgili promptu VS Code'daki Claude Code paneline yapıştır. Görev listesi ve
çalışma kuralları `PLAN_A.md`'de. Claude bir şey sorarsa cevapla; uzun bir koşudan önce süre
tahmini verecek.

**Kısa yol:** Aşağıdaki "Prompt A-TÜMÜ" kalan bütün işleri sırayla yaptırır ve her aşamada durup
sana sorar. Tek tek ilerlemek istersen A0–A7'yi kullan.

---

## Prompt A-TÜMÜ: Kalan işlerin hepsi, sırayla

```
Bu repo Deep Learning ders projemiz (Forecast, Then Route). Ben Muhammed İkbal'im, A rolündeyim. Benimle Türkçe konuş. Önce CLAUDE.md, PLAN.md, PLAN_A.md, PROMPTS_A.md ve docs/LOG.md'yi oku.

Durum: Kod, deneyler, makale taslağı (paper/main.pdf) ve slaytlar Özkan'ın bilgisayarında bitti; sonuçlar docs/LOG.md'de. Benim işim: (1) kurulum ve sonuçları kendi bilgisayarımda yeniden üretmek, (2) A rolündeki kodu anlamak, (3) makaleyi gözden geçirmek, (4) sunuma hazırlanmak. Aşağıdaki aşamaları sırayla yap. Her aşamanın sonunda bana 3-4 satırlık Türkçe özet ver, PLAN_A.md'deki ilgili kutuları işaretle ve bir sonrakine geçmeden "devam edeyim mi?" diye sor.

Kurallar: main'e asla push etme; her aşama için "a/<konu>" dalı aç ve bitince gh pr create ile PR aç. Commit mesajları İngilizce, Claude imzası yok. data/, .venv/, checkpoint'ler ve outputs/metrics dışındaki outputs dosyaları commit'lenmez. Yeniden üretim koşularının değiştirdiği outputs/metrics/*.csv dosyalarını commit'leme; farkları PR açıklamasına yaz ve git restore outputs/metrics ile geri al. 30 dakikadan uzun sürecek her indirme ya da eğitimden önce süre tahmini ver ve onayımı bekle. winget ile program kurmadan önce sor. Problem tanımını (CLAUDE.md "Problem definition") değiştirme.

Aşama 1 – Kurulum (PROMPTS_A.md A0 gibi): CLAUDE.md'deki "Machine" bölümü Özkan'ın bilgisayarını anlatıyor; önce benim ekran kartımı, belleğini ve compute capability'sini ölç. Eksik programları (git, Python 3.12, gh) winget ile kurmayı öner. scripts/setup_venv.ps1 çalıştır (kartım cu128 ile uyumsuzsa pytorch.org'dan uygun komutu bul), scripts/check_env.py hepsi OK olana kadar düzelt, pytest çalıştır (45 test geçmeli).

Aşama 2 – Veri (A1 gibi): ftr.data.download_ibb önce --dry-run ile listele, hızıma göre süre tahmini ver (~5 GB). İndir, ftr.data.download_weather ve ftr.data.build all çalıştır. 516 hücre, T = 32.184 saat ve %94,3 gözlem oranı çıkmalı; git diff --stat outputs/metrics ile repodakiyle karşılaştır.

Aşama 3 – Baseline'lar (A2 gibi): ftr.forecast_eval çalıştır, forecast_baselines.csv'yi repodakiyle karşılaştır (LightGBM'de çok küçük fark olabilir).

Aşama 4 – DL modelleri ve regret (A3 gibi): Özkan'ın gönderdiği ftr_checkpoints zip'i elimdeyse önce onu repo köküne açıp outputs klasörünü outputs_ozkan adıyla yedekle ki sonuçları karşılaştırabilelim. Sonra benim GPU'mda --time-steps 20 ve --mem-test ile süre ve belleği ölç, tam eğitimin süresini söyle ve onayımı bekle. LSTM ve Graph WaveNet'i eğit; ardından ftr.forecast_eval --combine lstm gwnet, ftr.routing.graph, ftr.routing.regret --methods freeflow snaive histavg lgbm lstm gwnet, ftr.stats ve ftr.drift çalıştır. Test MAE (LSTM 2,53, GWNet 2,55) ve regret (5,9–6,6 s) LOG'dakine ±0,05 km/h civarında yakın olmalı; daha büyük farkın nedenini araştır. "a/yeniden-uretim" dalında, karşılaştırma tablosuyla PR aç.

Aşama 5 – Kodu anlamak (A4 gibi): data/build.py, data/dataset.py, models/baselines.py, lgbm.py, common.py, lstm.py, gwnet.py ve train.py'yi her biri için 4-5 cümleyle Türkçe açıkla. Sonunda hocanın sorabileceği 8 soru ve kısa cevaplarını ver (graf neden işe yaramadı, doğrulama neden 23 gün, LightGBM neden DL'den iyi, regret neden düşmedi, sızıntı nasıl engellendi gibi). Kod değiştirme.

Aşama 6 – Makale (A6 gibi): paper/main.tex ve paper/main.pdf'i oku; Data, Method ve Experiments bölümlerini kodla ve docs/LOG.md ile karşılaştır. Yanlış, eksik ya da belirsiz yerleri liste hâlinde göster, ben seçince düzelt. Sayıları elle yazma: python -m ftr.paper ile üretilir. Derle (tectonic main.tex ya da Overleaf), hâlâ 4 sayfa olduğunu kontrol et. "a/makale" dalında PR aç.

Aşama 7 – Sunum ve demo: Slaytlar Özkan'da (bana link olarak paylaşacak; sen açamazsın). docs/sunum_plani.md'ye göre benim anlatacağım slaytlar 1, 3, 4'ün ilk kısmı, 5 ve 7. Bunlar için 1'er dakikalık anlatım metni yaz ve sayıları LOG ile doğrula. Sonra python -m ftr.viz.demo ile outputs/figures/demo.html'i üret, tarayıcıda açmamı söyle ve sunum_plani.md'deki ekran kaydı adımlarını bana adım adım hatırlat.

Bitince bütün aşamaların tek sayfalık Türkçe özetini ve Özkan'a iletmem gereken notları ver.
```

---

## Prompt A0: Kurulum ve ortam testi

```
Bu repo Deep Learning ders projemiz. Ben Muhammed İkbal'im, A rolündeyim. Önce CLAUDE.md, PLAN.md, PLAN_A.md ve docs/LOG.md'yi oku. Benimle Türkçe konuş.

Dikkat: CLAUDE.md'deki "Machine" bölümü ekip arkadaşım Özkan'ın bilgisayarını anlatıyor. Benim bilgisayarım farklı olabilir; önce onu ölç.

1. winget, git, Python 3.12 (py -3.12), gh ve nvidia-smi var mı, sürümleri ne, kontrol et. Eksikleri winget ile kurmayı öner, ben onaylayınca kur. Her kurulumdan sonra PATH'i yenile.
2. Ekran kartımın adını, belleğini ve compute capability'sini söyle. NVIDIA GPU yoksa bunu açıkça söyle ve DL eğitimi için seçenekleri (Colab, Özkan'dan checkpoint) özetle.
3. scripts/setup_venv.ps1'i çalıştır. Kartım cu128 sürümüyle uyumlu değilse pytorch.org'dan uygun komutu bul ve onu kullan.
4. scripts/check_env.py hepsi OK diyene kadar düzelt. Sonra pytest çalıştır.
5. "a/kurulum" adında bir dal aç. Sadece gerçekten gereken bir düzeltme olduysa commit'le; main'e push etme.

Sonunda kurulu sürümleri, GPU bilgisini ve test sonucunu kısa bir Türkçe tabloyla özetle, PLAN_A.md'deki A0 kutularını işaretle.
```

---

## Prompt A1: Veriyi yeniden üret

```
PLAN_A.md'deki A1'i yap. Önce planını kısaca göster.

1. İBB verisini (2021-06 → 2025-01, 44 dosya, ~5 GB) ftr.data.download_ibb ile indir. Önce --dry-run ile listele ve bağlantı hızımla süre tahmini ver; 30 dakikayı geçecekse onayımı al. Portal engellerse dur ve elle indirmem gereken dosyaların listesini ver.
2. ftr.data.download_weather ve ftr.data.build all çalıştır.
3. Sonuçları repodakiyle karşılaştır: git diff --stat outputs/metrics ve eda_summary.json / eda_tensors.json içindeki sayılar (516 hücre, T = 32.184, gözlem oranı %94,3). Fark varsa nedenini araştır.
4. Değişen CSV'leri commit'leme; aynıysa git restore outputs/metrics ile geri al.

Bitince docs/LOG.md'ye "(A)" etiketiyle bir satır ekle, PLAN_A.md'de A1 kutularını işaretle ve Türkçe kısa özet ver.
```

---

## Prompt A2: Baseline'ları yeniden üret

```
PLAN_A.md'deki A2'yi yap. ftr.forecast_eval'i dört baseline ile çalıştır (LightGBM ~3–5 dk sürer). outputs/metrics/forecast_baselines.csv'yi repodaki sürümle (git diff ve git show HEAD:outputs/metrics/forecast_baselines.csv) karşılaştır: serbest akış, tarihsel ortalama ve mevsimsel naive birebir aynı olmalı; LightGBM'de farklı CPU çekirdek sayısından gelen çok küçük farklar olabilir, büyüklüğünü söyle. Kontrol "tarihsel ortalama < serbest akış" geçmeli. Sonuçları Türkçe tabloyla özetle, LOG'a "(A)" satırı ekle, A2 kutusunu işaretle.
```

---

## Prompt A3: DL modelleri ve regret'i yeniden üret

```
PLAN_A.md'deki A3'ü yap. Önce planını göster, ben onaylayınca uygula.

1. Benim GPU'mda ftr.train --model lstm --time-steps 20 ve --model gwnet --time-steps 20 ile adım süresini, --mem-test ile belleği ölç. Bellek yetmiyorsa --batch-size'ı düşür. Tam eğitimlerin süresini tahmin et; 30 dakikayı geçen koşu için onayımı bekle.
2. LSTM ve Graph WaveNet'i eğit, ardından: ftr.forecast_eval --combine lstm gwnet, ftr.routing.graph, ftr.routing.regret --methods freeflow snaive histavg lgbm lstm gwnet, ftr.stats.
3. Test MAE'lerini ve regret'i docs/LOG.md'deki sayılarla karşılaştır (LSTM 2,53, GWNet 2,55, regret 5,9–6,6 s). GPU farkından dolayı ±0,05 km/h civarı fark normal; daha büyükse nedenini araştır.
4. "a/yeniden-uretim" dalında bir PR aç: açıklamada hangi sayıların aynı, hangilerinin ne kadar farklı çıktığını tablo hâlinde yaz. Metrik CSV'lerini commit'leme, sadece LOG ve PLAN_A değişsin.

Türkçe kısa özet ver.
```

---

## Prompt A4: Kodu sahiplen

```
A rolündeki kodu anlamam gerekiyor; sunumda ve makalede ben anlatacağım. Sırayla şu dosyaları oku ve her biri için 4–5 cümleyle Türkçe açıkla: ne yapıyor, girdisi ve çıktısı ne, kritik tasarım kararı ne, neyi test ediyoruz.

src/ftr/data/build.py, src/ftr/data/dataset.py (sızıntı nasıl engelleniyor), src/ftr/models/baselines.py, src/ftr/models/lgbm.py, src/ftr/models/common.py (tarihsel ortalama önceliği ve ortak decoder neden), src/ftr/models/lstm.py (hücre alt-örneklemesi neden doğru), src/ftr/models/gwnet.py (dilation'lar, [B, C, T, N] düzeni), src/ftr/train.py.

Sonunda hocanın sorabileceği 8 soruyu ve kısa cevaplarını listele (örneğin: graf neden işe yaramadı, doğrulama neden 23 gün, LightGBM neden DL'den iyi, regret neden düşmedi). Kod değiştirme.
```

---

## Prompt A5: Sunum slaytlarım

```
Slaytlar hazır, Özkan link olarak paylaşacak (sen açamazsın). docs/sunum_plani.md'ye göre benim anlatacağım slaytlar 1, 3, 4'ün ilk kısmı, 5 ve 7. Bunlar için 1'er dakikalık anlatım metni yaz, sayıları docs/LOG.md ile doğrula. Sonra python -m ftr.viz.demo ile outputs/figures/demo.html'i üret ve sunum_plani.md'deki ekran kaydı adımlarını bana adım adım hatırlat.
```

---

## Prompt A6: Makale gözden geçirme

```
paper/main.tex ve paper/main.pdf'i oku. Data, Method ve Experiments bölümlerini kod ve docs/LOG.md ile karşılaştır: yanlış ya da eksik anlatılan bir şey, kodla uyuşmayan bir iddia, belirsiz bir cümle var mı? Bulduklarını liste hâlinde göster, ben seçince düzelt. Sayıları elle yazma: makaledeki sayılar paper/generated/numbers.tex'teki makrolardan geliyor; sonuç değişirse python -m ftr.paper çalıştır. Sonra paper klasöründe derle (tectonic main.tex ya da Overleaf) ve hâlâ 4 sayfa olduğunu kontrol et. "a/makale" dalında PR aç.
```

---

## Prompt A7 (isteğe bağlı): Graph WaveNet ayarı

```
PLAN_A.md'deki A7'yi yap. Makalede "Graph WaveNet ayarlanmadı" diye bir sınırlılık var; bunu küçük bir taramayla test edelim. Önce planını ve süre tahminini göster, ben onaylayınca başla.

Doğrulama MAE'sine göre en fazla 6 koşu: öğrenme oranı {5e-4, 1e-3}, kanal {32, 64}, öğrenilen komşuluk açık/kapalı, dropout {0.3, 0.1} arasından mantıklı bir alt küme seç (ftr.train --model gwnet --tag gwnet_<ayar> --lr ... --hidden ...; gerekiyorsa train.py'ye --dropout ve --no-adaptive seçenekleri ekle, testlerini yaz). Seçimi sadece doğrulamaya göre yap; test sonucunu seçimden sonra bak. Doğrulama 23 gün olduğu için farklar gürültülü olabilir, bunu raporda belirt.

Sonuçları outputs/metrics/sweep_gwnet.csv'ye yaz, LOG'a "(A)" satırı ekle. Seçilen ayar ana GWNet'ten anlamlı biçimde iyiyse (ftr.stats ile) bunu Özkan'a PR açıklamasında öner; ana tabloyu ve makaleyi birlikte karar vermeden değiştirme. "a/gwnet-ayar" dalında PR aç.
```
