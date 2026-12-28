# 5 dakikalık sunum metni

Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN

Tek devir var: **slayt 1–3 Özkan, slayt 4–6 Muhammed İkbal.** Toplam yaklaşık 4 dk 20 sn.
Metin 564 kelime. Hoca okumayı ve ezberi istemiyor: metni birkaç kez okuyup kapat, sonra
slayttaki sayılara ve başlığa bakarak kendi cümlelerinle anlat.

---

## ÖZKAN

### Sayfa 1: Forecast, Then Route (15 sn)

Hello everyone. I am Özkan, and this is Muhammed İkbal.
Our project is called Forecast, Then Route.
The question is simple: if we can forecast tomorrow's traffic in Istanbul, can we plan better routes?

*Hatırlatma: isimler, proje adı, soru*

### Sayfa 2: Tonight we plan tomorrow's trip (45 sn)

Let me start with one real example.
This is a trip in Istanbul on the second of January 2025. It is fourteen kilometres.
The green route is planned with empty-road speeds. The planner thinks there is no traffic, and it says twenty-four minutes.
But in the real traffic, this trip took forty-six minutes. We lost twelve minutes.
The grey route is the best route on that day, and a forecast can find it.
So in our project we measure two things. First, how wrong the forecast is. Second, how much time the route loses in the real traffic. We call this lost time "regret".

*Hatırlatma: yeşil rota 24 → 46 dakika, 12 dakika kayıp, gri en iyi rota, iki ölçü*

### Sayfa 3: Open city data, six models, one router (50 sn)

Our data is open data from the Istanbul municipality.
It gives the average speed of every area of the city, for every hour. We use forty-four months, up to January 2025, and 516 areas in the city centre.
We also add weather and public holidays.
Every night at midnight, the model looks at the last week and predicts all twenty-four hours of the next day.
We test six models. The simplest one is the historical average. The two deep learning models are an LSTM and Graph WaveNet.
Then our route planner uses each forecast, and we check every route with the real traffic of that day.
Now Muhammed İkbal will show you the results.

*Hatırlatma: İBB, 44 ay, 516 bölge, hava ve tatil, geçen hafta → yarın, altı model*

---

## MUHAMMED İKBAL

### Sayfa 4: Learned models beat the simple average (45 sn)

Thank you. Here are the forecast results for January 2025.
The number is the average error, in kilometres per hour.
Empty-road speed is very bad: almost thirteen kilometres per hour wrong.
The historical average is already good: 2.8.
All learned models are better than the average, on almost every test day.
LightGBM is the best, with 2.47. Our two deep models are very close, about 2.5, but they do not beat LightGBM.
On the chart you can see they are better at almost every hour of the day.

*Hatırlatma: hata km/saat, 13 / 2.8 / 2.5, LightGBM en iyi*

### Sayfa 5: Better forecasts, but the same routes (60 sn, ana bulgu)

This is our main result.
We planned one thousand random trips in January, and we checked every route with the real traffic.
Better forecasts give a better arrival time: about fifteen seconds better per trip. This difference is real; we tested it.
But the route itself almost does not change. The difference is less than one second, and it is not significant.
Only big errors hurt the route. With empty-road speeds we lose thirty-eight seconds per trip.
So a good forecast tells you when you will arrive. But even a simple forecast is enough to choose which road to take.

*Hatırlatma: 1.000 sefer, varış 15 sn daha iyi, rota aynı, sadece büyük hata bozuyor*

### Sayfa 6: Holidays and weather help, the graph does not (45 sn)

Finally, we removed one input at a time and trained the model again.
Without holiday data, New Year's Day goes very wrong: the error almost doubles.
Without weather, the routes lose more time.
And the graph between areas did not help: Graph WaveNet was even a little better without it.
Our main limit is that we have only one test month, because the data ends in January 2025.
The code and the paper are on GitHub.
Thank you for listening. We are happy to answer your questions.

*Hatırlatma: tatil, hava, graf işe yaramadı, tek test ayı, teşekkür*

---

## Sorulursa: basit İngilizce cevaplar

**Why did the graph not help?** (Graf neden işe yaramadı?)
We are not sure, but we have an idea. Each area already sees its own last week, and the calendar tells it what kind of day tomorrow is. For the next day, the neighbours may not add new information.

**Why is LightGBM better than the deep models?** (LightGBM neden daha iyi?)
The daily pattern is very regular, so a simpler model can learn it well. The difference is small, less than 0.1 kilometres per hour. Also, we did not tune Graph WaveNet much.

**Why don't the routes improve?** (Rotalar neden iyileşmiyor?)
To choose a road, the forecast only needs to know which road is faster. Small errors usually do not change that order. Big errors do.

**How do you know the model does not see the future?** (Model gelecekten kopya çekiyor mu?)
The speed input stops at midnight, and we have an automatic test for this. The test month was never used in training. One thing to know: we use the real weather of the next day, not a weather forecast.

**Why only one test month?** (Neden tek ay?)
The published data ends in January 2025. We trained until November 2024, used December for validation, and January for the test.

**How long did the training take?** (Eğitim ne kadar sürdü?)
On one RTX 5060, the LSTM took about three minutes and Graph WaveNet about fifty-two minutes.

**Who did what?** (Kim ne yaptı?)
Bunu hazır cümleyle değil, gerçekte ne yaptıysanız ona göre kendiniz cevaplayın.
