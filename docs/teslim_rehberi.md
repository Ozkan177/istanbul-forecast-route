# Teslim rehberi

Hocanın 29 Aralık 2026 tarihli kurallarına göre. Teslim tarihi final sınavından hemen sonra; kesin
tarih ve yükleme sayfası ayrıca duyurulacak.

| Ne | Kural | Durum |
|---|---|---|
| Makale | 4 sayfa, IEEE şablonu, LaTeX, PDF | Hazır: `paper/main.pdf`. İkiniz okuyacaksınız |
| Video | En fazla 5 dakika, YouTube, Public ya da Unlisted | Siz çekeceksiniz |
| Video linki | Abstract'ın ilk cümlesi | Yeri hazır, link gelince betik koyuyor |
| Kod linki | Makalenin içinde, girişsiz açılmalı | Makalede var. Repo public yapılmalı |
| Dosya adı | Numaralar tire ile, boşluk ve isim yok | `20220808057-20220808037_DLFinalPaper.pdf` |

Her takımdan **tek PDF** yüklenir. Kim yükleyecekse önceden kararlaştırın.

## 1. Makaleyi okuyun

`paper/main.pdf` dosyasını ikiniz de baştan sona okuyun. Anlamadığınız cümle kalmasın: size uymayan
cümleyi `paper/main.tex` içinde kendi sözünüzle değiştirin. Sayıları elle değiştirmeyin, onlar
sonuç dosyalarından geliyor.

## 2. Videoyu çekin

1. Slaytlar: https://claude.ai/artifact/Wqd5d9KEnbJjX62U8GS5TN (6 sayfa). Metin: `docs/sunum_5dk.md`,
   B bölümü ile D'deki iki paragraf, toplam yaklaşık 3 dk 35 sn.
2. En kolayı Zoom, Google Meet ya da Teams: ikiniz girin, biriniz slaytları tam ekran paylaşsın,
   toplantıyı kaydedin. Kameralar açık olursa iyi olur ama şart değil.
3. Son cümleyi videoya göre söyleyin: "Thank you for watching."
4. Kaydı izleyin: ses anlaşılıyor mu, slayttaki yazılar okunuyor mu, süre 5:00'ın altında mı?
   Ekranda bildirim, özel mesaj ya da başka birinin adı görünmesin.

## 3. YouTube'a yükleyin

- Görünürlük: **Unlisted (Liste dışı)** yeterli. **Private olursa hoca açamaz.**
- "Made for kids": No.

Başlık:

> Forecast, Then Route: Day-Ahead Traffic Forecasting for Istanbul (Deep Learning Project)

Açıklama:

> Özkan Damdelen and Muhammed İkbal Ceyhan, Computer Engineering, Akdeniz University.
> Term project for the Deep Learning course, 2026.
>
> We forecast the traffic speeds of Istanbul one day ahead and test whether better forecasts also give better routes.
>
> Code: https://github.com/Ozkan177/istanbul-forecast-route
>
> Data: IBB Open Data Portal (hourly traffic density). Weather: Open-Meteo, ERA5 (CC BY 4.0).
> Road map: © OpenStreetMap contributors (ODbL).

## 4. Repoyu public yapın

GitHub'da Settings > General > en altta "Change repository visibility" > Public.

## 5. Son PDF'i üretin

```powershell
.venv\Scripts\python scripts\make_submission.py --video https://youtu.be/VIDEO
```

Betik linki abstract'a koyar, PDF'i derler ve şunları kontrol eder: 4 sayfa mı, şablon yazısı kalmış
mı, video ve repo girişsiz açılıyor mu, video 5 dakikayı geçiyor mu. Hepsi tamamsa
`submission/20220808057-20220808037_DLFinalPaper.pdf` dosyasını yazar. Bir şey eksikse dosyayı
vermez, eksiği söyler.

## 6. Yüklemeden önce

- [ ] PDF'i açtım, 4 sayfa
- [ ] PDF'teki video ve kod linkine gizli pencerede tıkladım, ikisi de açıldı
- [ ] Dosya adı doğru
