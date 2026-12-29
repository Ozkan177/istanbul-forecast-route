# 5 dakikalık sunum metni

Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN

**Sayfa 1–3 Özkan, sayfa 4–6 Muhammed İkbal.** Tek devir var. Metin 317 kelime, yaklaşık 2 dk 35 sn.
Hoca okumayı ve ezberi istemiyor: provada kalın hatırlatmaya bakıp kendi cümlelerinizle anlatın.

---

## ÖZKAN

### Sayfa 1: Forecast, Then Route (15 sn)

Hello. My name is Özkan Damdelen, and this is Muhammed İkbal Ceyhan.
In this project, we forecast the traffic speed in Istanbul one day ahead and use the forecasts for route planning.
Our question is whether better forecasts also give better routes.

**İsimler → bir gün sonrasını tahmin → soru: rota da iyileşiyor mu?**

### Sayfa 2: Route planning without traffic data (25 sn)

This example shows the problem.
The orange route was planned with free-flow speeds, that is, without traffic. The planned time was 24 minutes, but the real travel time was 46 minutes.
The best route took 34 minutes. We call this 12-minute difference routing regret.

**Turuncu: plan 24, gerçek 46 → en iyi 34 → fark 12 dk = routing regret**

### Sayfa 3: Dataset and experimental setup (35 sn)

We use the open traffic data of the Istanbul municipality: 44 months of hourly speeds for 516 areas. We also use holiday and weather data.
The input is the last seven days, and the output is the 24 hourly speeds of the next day.
We compare six models: four baselines, an LSTM and Graph WaveNet. An A* algorithm then plans the routes.
Muhammed İkbal will present the results.

**İBB, 44 ay, 516 bölge → 7 gün girdi, 24 saat çıktı → 6 model, A\* → sözü ver**

---

## MUHAMMED İKBAL

### Sayfa 4: Mean absolute error of the forecasts (25 sn)

Thank you. This chart shows the mean absolute error in January 2025, our test month.
The error of the historical average is 2.81 kilometres per hour. LightGBM has the lowest error, 2.47. The LSTM and Graph WaveNet are close to it.
All three trained models are significantly better than the historical average.

**Tarihsel ortalama 2.81 → LightGBM 2.47 → derin modeller yakın → fark anlamlı**

### Sayfa 5: Arrival time error and routing regret (30 sn, ana bulgu)

Next, we tested the routes on 1,000 trips.
The trained models reduce the arrival time error by 13 to 16 seconds per trip. This is statistically significant.
The routing regret decreases by less than one second. This is not significant.
So better forecasts improve the arrival time estimate, but not clearly the route.

**1.000 sefer → varış hatası 13–16 sn az (anlamlı) → regret 1 sn'den az (anlamlı değil)**

### Sayfa 6: Effect of holidays, weather and the graph (25 sn)

Finally, we removed one input at a time.
Without holiday data, the error on New Year's Day increases from 3.1 to 5.8. Without weather data, the regret increases by 1.2 seconds. The graph did not reduce the error.
Our main limitation is that we have only one test month.
Thank you for listening. We can take your questions.

**Tatil 3.1 → 5.8 → hava +1.2 sn → graf fayda etmedi → tek test ayı → teşekkür**

---

## Sorulursa: kısa cevaplar

**Why did the graph not help?** (Graf neden işe yaramadı?)
We are not certain. One possible reason is that each area's own last week already contains most of the information for the next day.

**Why is LightGBM better?** (LightGBM neden daha iyi?)
Daily traffic is very regular, so a simpler model can learn it well. The difference is small, less than 0.1 kilometres per hour. We also did not tune Graph WaveNet much.

**Why don't the routes improve?** (Rotalar neden iyileşmiyor?)
The planner only needs to know which road is faster. Small errors usually do not change this order. Large errors do: with free-flow speeds, the regret is 38 seconds per trip.

**Does the model see the future?** (Model gelecekten kopya çekiyor mu?)
No. The speed input stops at midnight, and an automatic test checks this. However, we use the observed weather of the next day, not a weather forecast.

**Why only one test month?** (Neden tek ay?)
The open data ends in January 2025. We trained until November 2024 and used December for validation.

**How long did the training take?** (Eğitim ne kadar sürdü?)
On one RTX 5060, the LSTM took three minutes and Graph WaveNet took fifty-two minutes.

**Who did what?** (Kim ne yaptı?)
Bunu hazır cümleyle değil, gerçekte ne yaptıysanız ona göre kendiniz cevaplayın.
