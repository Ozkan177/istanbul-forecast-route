# 5 dakikalık sunum metni

Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN

**Sayfa 1–3 Özkan, sayfa 4–6 Muhammed İkbal.** Tek devir var. Metin 201 kelime, yaklaşık 2 dakika.
Hoca okumayı ve ezberi istemiyor: provada kalın hatırlatmaya bakıp kendi cümlelerinizle anlatın.

---

## ÖZKAN

### Sayfa 1: Forecast, Then Route (10 sn)

Hi, I am Özkan, and this is Muhammed İkbal.
Our question is: if we forecast tomorrow's traffic, can we find better routes in Istanbul?

**İsimler → soru**

### Sayfa 2: Tonight we plan tomorrow's trip (20 sn)

Here is one real trip.
The orange route ignores traffic. It promised twenty-four minutes, but it took forty-six.
The purple route was twelve minutes faster.
We call this lost time "regret".

**Turuncu 24 → 46 → mor 12 dakika daha hızlı → "regret"**

### Sayfa 3: Open city data, six models, one router (25 sn)

We use open traffic data from the Istanbul municipality: forty-four months, hour by hour. We add holidays and weather.
The model predicts the next day, the router plans the trip, and we check it with the real traffic.
Muhammed will show you the results.

**İBB, 44 ay → tatil ve hava → tahmin, rota, kontrol → sözü ver**

---

## MUHAMMED İKBAL

### Sayfa 4: Trained models beat the simple average (20 sn)

Thank you. This is the average error.
The historical average is wrong by 2.8 kilometres per hour. Our trained models are better, about 2.5.
LightGBM is the best, and our two deep models are very close.

**2.8 → 2.5 → en iyi LightGBM, derin modeller çok yakın**

### Sayfa 5: Better forecasts, but the same routes (25 sn, ana bulgu)

This is our main result. We tested one thousand trips.
Better forecasts make the arrival time better, by about fifteen seconds.
But the route almost does not change.
So a simple forecast is enough to choose the road.

**1.000 sefer → varış tahmini 15 sn daha iyi → rota aynı**

### Sayfa 6: Holidays and weather help, the graph does not (20 sn)

Holidays matter: without them, the New Year error almost doubles.
Weather helps too. The graph between areas did not help.
Our limit is one test month.
Thank you!

**Tatil → hava → graf işe yaramadı → tek test ayı → teşekkür**

---

## Sorulursa: kısa cevaplar

**Why did the graph not help?** (Graf neden işe yaramadı?)
We are not sure. Maybe each area's own last week already tells enough about the next day.

**Why is LightGBM better?** (LightGBM neden daha iyi?)
Daily traffic is very regular, so a simpler model learns it well. The difference is small, less than 0.1. We also did not tune Graph WaveNet much.

**Why don't the routes improve?** (Rotalar neden iyileşmiyor?)
The planner only needs to know which road is faster. Small errors do not change that. Big errors do: with empty-road speeds we lose thirty-eight seconds per trip.

**Does the model see the future?** (Model gelecekten kopya çekiyor mu?)
No. The speed input stops at midnight, and we test this automatically. But we use the real weather of the next day, not a weather forecast.

**Why only one test month?** (Neden tek ay?)
The open data ends in January 2025. We trained until November 2024 and used December for validation.

**How long did the training take?** (Eğitim ne kadar sürdü?)
On one RTX 5060: three minutes for the LSTM, fifty-two minutes for Graph WaveNet.

**Who did what?** (Kim ne yaptı?)
Bunu hazır cümleyle değil, gerçekte ne yaptıysanız ona göre kendiniz cevaplayın.
