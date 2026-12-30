# 5 dakikalık sunum metni

Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN

**Sayfa 1–3 Özkan, sayfa 4–6 Muhammed İkbal.** Tek devir var.


| Bölüm | Ne için | Süre |
|---|---|---|
| A. Resmi metin | Akademik dil | yaklaşık 2 dk 30 sn |
| B. Doğal metin | Konuşur gibi anlatım | yaklaşık 3 dk 5 sn |
| C. Kart | Sunumda elde tutmak için, sadece anahtar kelimeler | – |
| D. Baştan sona ne yaptık, ne işe yaradı | Metne eklenebilir, "projeyi özetle" sorusuna da cevap | B ile birlikte toplam yaklaşık 3 dk 35 sn |
| E. Demo | Sayfa 3 ile 4 arasında, Özkan gösterir | yaklaşık 35 sn; B + D + E toplam yaklaşık 4 dk 10 sn |

**Öneri:** Provada B'yi okuyun, sunumda sadece C'ye bakın. Cümleler her seferinde biraz farklı çıksın;
ezber havasını asıl bu bozar. Takılırsanız slayttaki sayıyı elinizle gösterip onu okuyun.

---

## A. Resmi metin

### ÖZKAN

**Sayfa 1**

Hello. My name is Özkan Damdelen, and this is Muhammed İkbal Ceyhan.
In this project, we forecast the traffic speed in Istanbul one day ahead and use the forecasts for route planning.
Our question is whether better forecasts also give better routes.

**Sayfa 2**

This example shows the problem.
The orange route was planned with free-flow speeds, that is, without traffic. The planned time was 24 minutes, but the real travel time was 46 minutes.
The best route took 34 minutes. We call this 12-minute difference routing regret.

**Sayfa 3**

We use the open traffic data of the Istanbul municipality: 44 months of hourly speeds for 516 areas. We also use holiday and weather data.
The input is the last seven days, and the output is the 24 hourly speeds of the next day.
We compare six models: four baselines, an LSTM and Graph WaveNet. An A* algorithm then plans the routes.
Muhammed İkbal will present the results.

### MUHAMMED İKBAL

**Sayfa 4**

Thank you. This chart shows the mean absolute error in January 2025, our test month.
The error of the historical average is 2.81 kilometres per hour. LightGBM has the lowest error, 2.47. The LSTM and Graph WaveNet are close to it.
All three trained models are significantly better than the historical average.

**Sayfa 5 (ana bulgu)**

Next, we tested the routes on 1,000 trips.
The trained models reduce the arrival time error by 13 to 16 seconds per trip. This is statistically significant.
The routing regret decreases by less than one second. This is not significant.
So better forecasts improve the arrival time estimate, but not clearly the route.

**Sayfa 6**

Finally, we removed one input at a time.
Without holiday data, the error on New Year's Day increases from 3.1 to 5.8. Without weather data, the regret increases by 1.2 seconds. The graph did not reduce the error.
Our main limitation is that we have only one test month.
Thank you for listening. We can take your questions.

---

## B. Doğal metin

### ÖZKAN

**Sayfa 1**

Hi everyone. I'm Özkan, and this is Muhammed İkbal.
Our project is about traffic in Istanbul. We wanted to answer one question: if we can forecast tomorrow's traffic, can we also choose a better road?

**Sayfa 2** *(turuncu rotayı göster)*

Let me start with an example. Look at the orange route. Here the planner didn't know anything about the traffic. It said 24 minutes, but in reality it took 46.
*(mor rotayı göster)* The purple one was the best route that day. It took 34 minutes.
So we lost about 12 minutes here. In the project, we call this "regret".

**Sayfa 3** *(kutuları sırayla göster)*

So, how does it work? The municipality shares hourly traffic speeds as open data. We took 44 months of it, and we added holidays and weather.
The model looks at the last seven days, and it gives us the next day, hour by hour.
We tried six models. Some of them are very simple, and two of them are deep learning.
Then our route planner uses these speeds, and we check the route with the real traffic.
Okay, Muhammed will continue with the results.

### MUHAMMED İKBAL

**Sayfa 4** *(çubukları göster)*

Thanks, Özkan. Here you can see how wrong each model is, on average. So a shorter bar is better.
The historical average is wrong by 2.8 kilometres per hour, and that's already not bad.
LightGBM is the best one, about 2.5. The purple bars are our deep learning models, and they're very close to it.

**Sayfa 5 (ana bulgu)** *(önce sol, sonra sağ grafik)*

This is our main result. We planned 1,000 trips and checked them with the real traffic.
On the left, you see the arrival time error. Here the better models really help: about 15 seconds less error per trip.
But now look at the right side. The bars are almost the same. So the route itself doesn't really get better.
In other words, if you just want to choose the road, a simple forecast is already enough.

**Sayfa 6** *(kartları sırayla göster)*

We also wanted to see which data really matters, so we took out one thing at a time.
Without holidays, the model gets New Year's Day wrong: the error goes from 3 to almost 6.
Weather helps a little too. But the graph, which connects the neighbouring areas, didn't help.
One thing to keep in mind: we could test only one month, because the open data ends there.
That's all from us. Thank you, and we're happy to take your questions.

---

## C. Kart (sunumda sadece buna bakın)

| Sayfa | Kim | Anahtar kelimeler |
|---|---|---|
| 1 | Özkan | names → Istanbul traffic → better forecast, better road? |
| 2 | Özkan | orange: 24 → 46 min · purple: 34 min · lost 12 min = regret |
| 3 | Özkan | open data, 44 months · holidays, weather · last 7 days → next day · 6 models → route → check |
| 4 | Muhammed | short bar = better · average 2.8 · LightGBM 2.5 · deep models close |
| 5 | Muhammed | 1,000 trips · left: 15 s better · right: same · simple forecast is enough for the road |
| 6 | Muhammed | no holidays: 3 → 6 · weather: a little · graph: no · one test month · thank you |

---

## D. Baştan sona ne yaptık, ne işe yaradı

### Söylemek için

**Ne yaptık** (Özkan, sayfa 3 metninin yerine)

Let me go through the project from start to end.
First, we downloaded 44 months of hourly traffic data. We cleaned it, and we added holidays and weather. So the models had good data to learn from.
Then we trained the models and compared them with simple methods. This way we can see if deep learning really helps.
After that, we connected the forecasts to the road map of Istanbul and built a route planner. So a speed forecast becomes something useful: a route and an arrival time.
Finally, we checked 1,000 trips with the real traffic. Muhammed will continue with the results.

**Ne işe yarar** (Muhammed, sayfa 6'da "One thing to keep in mind" cümlesinden önce)

So, what is this useful for? You can plan tomorrow's trip today, and you get a better arrival time.
We also learned something practical: to choose the road, you don't need a complex model. But holiday and weather data do help.

### Anlamak için

| Adım | Ne yaptık | Ne işe yaradı |
|---|---|---|
| 1. Veri | İBB'nin 44 aylık saatlik hız verisini indirdik (5 GB) | Model geçmiş trafikten öğreniyor |
| 2. Temizlik | Verinin eksik olduğu saatleri ve çok az araçlı ölçümleri ayıkladık | Model hatalı ölçümlerden öğrenmiyor |
| 3. Ek bilgi | Tatil, bayram ve hava durumunu ekledik | 1 Ocak gibi günlerde hata yarıya yakın azalıyor |
| 4. Basit yöntemler | Tarihsel ortalama, geçen haftanın aynı saati, trafiksiz hız ve LightGBM | Derin öğrenme gerçekten fark yaratıyor mu, onu ölçtük |
| 5. Derin öğrenme | LSTM ve Graph WaveNet eğittik | Hata tarihsel ortalamaya göre yaklaşık %10 azaldı, ama LightGBM'i geçemedi |
| 6. Harita | Hız tahminlerini İstanbul'un yol ağına aktardık (152 bin yol parçası) | Bölge hızından her yolun hızına geçtik |
| 7. Rota | Saate göre değişen hızla en kısa süreli yolu bulan A\* yazdık | Tahmin, rota ve varış saatine dönüştü |
| 8. Test | 1.000 seferi günün gerçek trafiğiyle karşılaştırdık | Varış tahmini iyileşti, rota seçimi belirgin değişmedi |
| 9. Çıkarma deneyi | Tatil, hava ve grafı tek tek çıkardık | Tatil ve hava işe yarıyor, graf yaramıyor |

---

## E. Demo (sayfa 3'ten sonra, Özkan)

Sayfa 3'ün son cümlesini ("Muhammed will continue...") demodan sonra söyleyin. Böylece devir yine tek kalır.

**Hazırlık**

1. Chrome'da iki sekme açın: slaytlar ve `outputs/figures/demo.html`. Demo için internet gerekli.
2. Demo sekmesinde yazılar okunsun diye Ctrl ve + ile yakınlaştırın (%150).
3. "Bakırköy → Levent" ve "12:00" seçili kalsın.
4. Zoom'da sekme değil **tüm ekranı** paylaşın, yoksa geçince demo görünmez. Bildirimleri kapatın.
5. Geçiş: tam ekrandan Esc ile çıkın, Ctrl+Tab ile demoya geçin, bitince Ctrl+Tab ile dönüp sayfa 4'ü açın.

**Söylemek için**

Now a short demo. This is a trip from Bakırköy to Levent, on the ninth of January. The forecast was made one day before.
*(yeşil "Graph WaveNet" satırını göster)* If we leave at noon, our model says 33 minutes. In the real traffic it also takes 33.
*(kalkışı 18:00 yap)* Now I change it to six in the evening. The model says 51 minutes, and it really takes 52.
So the same trip takes almost 20 minutes longer, and we could see this one day before.
Okay, Muhammed will continue with the results.

**Sorulursa:** Saat 18:00'de tarihsel ortalamanın rotası 49 dakika, yani 3 dakika daha iyi. Bunu saklamayın, ana
bulguyla uyumlu: "Yes, here the simple average found a better route. This is also our main result."

---

## Sorulursa: kısa cevaplar

**What does "statistically significant" mean here?** (Anlamlı ne demek?)
It means the difference is very unlikely to be random. We checked it with a bootstrap test on the same trips.

**Why did the graph not help?** (Graf neden işe yaramadı?)
We are not certain. Maybe each area's own last week already contains most of the information for the next day.

**Why is LightGBM better?** (LightGBM neden daha iyi?)
Daily traffic is very regular, so a simpler model can learn it well. The difference is small, less than 0.1 kilometres per hour. We also did not tune Graph WaveNet much.

**Why don't the routes improve?** (Rotalar neden iyileşmiyor?)
The planner only needs to know which road is faster. Small errors usually do not change this. Large errors do: with free-flow speeds, the regret is 38 seconds per trip.

**Does the model see the future?** (Model gelecekten kopya çekiyor mu?)
No. The speed input stops at midnight, and an automatic test checks this. However, we use the observed weather of the next day, not a weather forecast.

**Why only one test month?** (Neden tek ay?)
The open data ends in January 2025. We trained until November 2024 and used December for validation.

**How long did the training take?** (Eğitim ne kadar sürdü?)
On one RTX 5060, the LSTM took three minutes and Graph WaveNet took fifty-two minutes.

**Who did what?** (Kim ne yaptı?)
Bunu hazır cümleyle değil, gerçekte ne yaptıysanız ona göre kendiniz cevaplayın.
