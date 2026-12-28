# 5 dakikalık sunum rehberi

Hocanın kuralları: en fazla 5 dakika, İngilizce, okumak ve ezberlemek yok, işin bizim olduğu
belli olsun. Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN (6 slayt; "yöntem" ve
"demo" yedek slayt, sunumda atlanıyor, soru gelirse açılır).

## Akış

| # | Slayt | Kim | Süre |
|---|---|---|---|
| 1 | Forecast, Then Route | Özkan | 0:15 |
| 2 | Tonight we plan tomorrow's trip (harita, 12 dk kayıp) | Özkan | 0:45 |
| 3 | Open city data, six models, one router | Muhammed İkbal | 0:50 |
| 4 | Learned models beat the simple average | Muhammed İkbal | 0:45 |
| 5 | Better forecasts, but the same routes (ana bulgu) | Özkan | 1:00 |
| 6 | Holidays and weather help, the graph does not + kapanış | Muhammed İkbal, son 10 sn Özkan | 0:50 |
| | | **Toplam** | **~4:25** |

35 saniye pay kalıyor: takılırsan ya da araya girilirse yetişir.

## Ezberlemeden nasıl hazırlanılır

Her slaytın konuşmacı notunda iki şey var: **anahtar kelimeler** ve örnek cümleler. Cümleleri
ezberleme. Sadece anahtar kelimeleri aklında tut; her slaytta onlara bakıp kendi cümlenle anlat.

1. Notları bir kez oku, sonra kapat.
2. Telefonla süre tutarak slaytlara bakıp yüksek sesle anlat. Takıldığın yerde kısa cümle kur:
   "This is our data. It is open data from IBB."
3. Üç kere tekrarla, her seferinde farklı cümlelerle. Aynı cümleler çıkmaya başladıysa ezberliyorsun demektir; bilerek değiştir.
4. Bir kez ikiniz birlikte, süre tutarak prova yapın. 5 dakikayı geçerse önce slayt 4'teki grafiği anlatmayı atlayın.

İpuçları: Kısa cümle kur. Sayıları yuvarlak söyle ("about 15 seconds", "almost 13"). Bir kelimeyi
unutursan basitini kullan ("the best route" yerine "the fastest road"). Hata yapınca durma, devam et.

## Sorulursa: basit İngilizce cevaplar

**Why did the graph not help?** / Graf neden işe yaramadı?
"Neighbour areas get slow at the same hours, but our input already shows each area's own last week.
For tomorrow, the calendar is more important than the neighbours. Other studies also found no gain."

**Why is LightGBM better than the deep models?** / LightGBM neden daha iyi?
"Our data is not very large, and the daily pattern is very regular. A simple model learns it well.
The deep models are close, only 0.06 to 0.08 km/h worse."

**Why don't routes improve?** / Rotalar neden iyileşmiyor?
"To choose a road, the forecast only needs the right order: which road is faster. Small errors do not
change the order. Big errors do: empty-road speeds lose 38 seconds per trip."

**How do you know the model does not cheat?** / Model gelecekten kopya çekmiyor mu?
"The model only sees data before midnight. We have a test for this. Also, the test month was never
used in training."

**Why only one test month?** / Neden tek ay?
"IBB stopped publishing the data in January 2025. We trained until November 2024, used December for
validation and January for the test."

**How long did training take?** / Eğitim ne kadar sürdü?
"On one RTX 5060: the LSTM about 3 minutes, Graph WaveNet about 52 minutes."

**Who did what?** / Kim ne yaptı?
"Muhammed İkbal did the data, the baselines and the deep models. Özkan did the road network, the route
planner and the regret test. We wrote the paper together."
