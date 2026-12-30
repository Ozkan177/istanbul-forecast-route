# Sunum planı: Forecast, Then Route

Son ders sunumu, 6–8 slayt, yaklaşık 8–10 dakika + soru. Slayt metinleri İngilizce (makale ve öneri
İngilizce), konuşmacı notları Türkçe. Bütün sayılar `outputs/metrics/` tablolarından ve
`docs/LOG.md`'den; figürler `outputs/figures/` altında (PNG 300 dpi, PDF de var).

Konuşmacı dağılımı önerisi: 1–3 Muhammed İkbal (veri, tahmin), 4–6 Özkan (rota, regret, demo),
7 ikisi birlikte.

---

## 1. Problem: forecast tomorrow, route tomorrow

- Plan tomorrow's trips in Istanbul with a day-ahead traffic forecast (24 hourly speeds per cell).
- Judge forecasters twice: forecast error (MAE) **and** routing regret, the minutes a route
  planned on the forecast loses against the route planned on the traffic that really happened.
- Question: do deep models (LSTM, Graph WaveNet) and calendar/weather features give better routes?

**Figür:** `outputs/figures/route_example.png` (2 Ocak 14:46, 14 km: serbest akış rotası 24 dk vaat
ediyor, gerçekte 46,5 dk sürüyor; tarihsel ortalama ve Graph WaveNet oracle'ın 34,1 dk'lık rotasını seçiyor).

**Not:** Örnekle aç: "Serbest akışa göre çizilen rota 12 dakika kaybettiriyor." Regret'i bu
örnekle tanımla.

## 2. Data

- IBB hourly traffic density, Jun 2021 – Jan 2025, geohash-6 cells (~0.6 × 0.9 km), 44 monthly files (5 GB).
- Core region: 516 cells with ≥ 95% coverage, European-side centre (+ Kadıköy/Üsküdar).
- Added: Open-Meteo ERA5 weather (2 points), Turkish holidays incl. bayram and arife.
- Splits: train Jun 2021 – Nov 2024, validation Dec 2024, test Jan 2025.

**Figür:** `outputs/figures/cells_map.png` (sol yarı) + `outputs/figures/eda_speed_profile.png` (sağ panel ısı haritası).

**Not:** Saat dilimi kontrolü: hafta içi en düşük hız 18:00'da, veri yerel saatte. Veri kesintileri:
Aralık 2024'te 7 gün yok, doğrulama 23 güne düştü; dürüstçe söyle.

## 3. Method

- Issue time 00:00 of day t, input: the previous 168 h, target: the 24 h of day t+1.
- Baselines: free flow, historical average (cell × weekday × hour, holidays → Sunday),
  seasonal naive, LightGBM. Deep: LSTM and Graph WaveNet, both predicting a correction to the
  historical-average prior.
- Routing: cell speeds → OSM edge speeds (ratio method) → time-dependent A* (FIFO, hour-by-hour
  speeds) → re-time the route on the real speeds → regret vs the oracle route.

**Figür:** `outputs/figures/method_schema.png`

**Not:** Oran yöntemini bir cümleyle anlat: aynı hücredeki otoyol ve ara sokak kendi OSM hızını
korur, hücre sadece "bugün ne kadar yavaş" oranını verir.

## 4. Forecast results

- Test MAE (km/h): free flow 12.8, seasonal naive 3.4, historical average 2.81,
  Graph WaveNet 2.55, LSTM 2.53, LightGBM **2.47**.
- All learned models beat the historical average on 97–100% of test days (paired bootstrap, significant).
- The graph does not help: Graph WaveNet without the graph is better (2.49).

**Figür:** `outputs/figures/mae_by_hour.png`

**Not:** Tarihsel ortalama çok güçlü (MAPE %8); DL modelleri onu %9–10 geçiyor ama LightGBM'i
geçemiyor. Bunu bir başarısızlık gibi değil, bulgu olarak sun (2026 ön baskısı da grafın +1 saatte
fark yaratmadığını bulmuştu).

## 5. Routing results: the main finding

- 1,000 test trips (≥ 3 km, 06–22 h): mean regret free flow 38.5 s, seasonal naive 11.6 s,
  historical average 6.6 s, learned models 5.9–6.2 s.
- Learned models cut the ETA error significantly (72 → 56–59 s per trip), but **not** the regret:
  route choice changes only when the forecast is badly wrong.
- Holiday (1 Jan): seasonal naive collapses (53 s regret, 26% ETA error).

**Figür:** `outputs/figures/forecast_vs_regret.png` (gerekirse `regret_cdf.png` yedek slayt)

**Not:** Ana mesaj bu slayt: "Daha iyi tahmin → daha iyi ETA; daha iyi rota için büyük hatalardan
kaçınmak yeterli." Güven aralığını söyle: LightGBM − tarihsel ort. regret farkı −0,7 s [−2,2; +0,8].

## 6. Ablations

- No holiday features: 1 Jan MAE 3.11 → 5.77, regret +1.7 s (76% of it from the trips on 1 January; not quite significant over the month).
- No weather: regret +1.2 s (just significant). No graph: better (2.55 → 2.49).
- Raw cell speed instead of the ratio method: regret 6.2 → 7.9 s. Horizon: MAE 2.42 (next 24 h),
  2.53 (day t+1), 2.62 (one week ahead).

**Figür:** `outputs/figures/speed_profiles.png` (1 Ocak paneli: tatil bilgisi olan modeller gözlemi izliyor)

**Not:** Hipotezimiz takvim ve hava özelliklerinin regret'i azaltacağıydı: rota tarafında destekleniyor,
etki en çok tatilde.

## 7. Demo and what is left

- Live demo: `outputs/figures/demo.html`, pick a trip and a departure hour; compare historical
  average, Graph WaveNet and oracle routes with planned vs real minutes.
- Limitations: one test month, 23 validation days, cell speeds mix road classes, perfect-weather
  assumption, 9-day bayram extensions not modelled.
- Next: 4-page IEEE paper, code and data steps in the repo (`scripts/run_all.ps1`).

**Figür:** demo ekran görüntüsü (Kadıköy → Taksim, 17:00: Graph WaveNet ve tarihsel ortalama aynı
rotayı, oracle'ın 26,5 dk'lık rotasını seçiyor; Graph WaveNet'in planı 28,9 dk, tarihsel ortalamanınki 29,9 dk)

**Not:** Demo açılmazsa ekran kaydına geç (aşağıda). Dürüst örnek de göster: Bakırköy → Levent 18:00'de
tarihsel ortalama oracle rotasını (49,1 dk) seçiyor, Graph WaveNet'in rotası 52,0 dk sürüyor. Bu,
"regret'te anlamlı fark yok" bulgusunun canlı hâli.

---

## Demo yedeği: ekran kaydı

1. `outputs\figures\demo.html` dosyasını Chrome ya da Edge'de aç (internet gerekli: harita karoları
   OpenStreetMap'ten geliyor). Sunumdan önce bir kez açıp karoların önbelleğe alındığını kontrol et.
2. Windows'ta **Win + Alt + R** (Xbox Game Bar) ile kaydı başlat; ya da Ekran Alıntısı Aracı →
   Kayıt (Win + Shift + S, sonra video simgesi) ile sadece tarayıcı alanını seç.
3. Kayıt senaryosu (yaklaşık 60 saniye):
   - Kadıköy → Taksim, 17:00 seç (Boğaz geçişi); rotaların üzerine gel, planlanan ve gerçek süreleri
     göster (oracle 26,5 dk; Graph WaveNet planı 28,9, tarihsel ortalamanınki 29,9 dk, ikisi de
     gerçekte 26,5 dk).
   - Kalkışı 21:00 yap: trafik açılınca süreler 22–24 dk'ya iniyor.
   - Bakırköy → Levent, 18:00: tarihsel ortalama oracle rotasını (49,1 dk) seçiyor, Graph WaveNet'in
     rotası 52,0 dk sürüyor.
4. Kaydı durdur (Win + Alt + R). Dosya `Videolar\Captures` klasörüne düşer; `docs\demo_kaydi.mp4`
   olarak kopyala ama repoya ekleme (büyük dosya), sunum bilgisayarına ayrıca al.
5. Sunumda canlı demo açılmazsa videoyu oynat.

## Hazırlık listesi

- [ ] Slaytları bu plana göre hazırla (6–8 slayt), figürleri PDF sürümlerinden ekle
- [ ] `demo.html`'i sunum bilgisayarında dene, ekran kaydını al
- [ ] Sayıları son kez `docs/LOG.md` ile karşılaştır
- [ ] Kim hangi slaytı anlatacak, prova (8–10 dk)
