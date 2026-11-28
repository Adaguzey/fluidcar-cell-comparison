"""
FLUIDCAR - model.py : Modelin kendisi (mimari)

SOZLESME (egit.py bu sozlesmeye guvenir; kendi mimarinizi yazarken buna uyun):
    GIRDI  goruntu : (B, T, 2, 3, H, W)  float, 0..1   -> B ornek, T kare, 2 kamera (0=genis, 1=dar)
           arac    : (B, T, F)           float          -> hiz, ivme, donus hizi (normalize edilmis)
           dt      : (B, T)             float, istege bagli -> her karenin bir oncekiyle arasindaki sure, ADIM
                                                              biriminde (1.0 = normal 0,1 sn; 2.0 = arada bir kare
                                                              eksik). Verilmezse hepsi 1.0 (eski davranis, birebir).
    CIKTI  (B, 3)  -> [direksiyon (-1..+1), gaz (0..1), fren (0..1)]  -- son karenin tahmini

Uc parca:
    1) GOZ      : Kucuk bir evrisimli ag (CNN). Her kareyi 64 sayilik bir ozete cevirir.
                  Iki kamera AYNI gozu kullanir (agirlik paylasimi) -> parametre ikiye katlanmaz.
    2) BIRLESTIR: Iki kameranin ozeti + arac bilgisi yan yana -> 128 sayi.
    3) HUCRE    : T kareyi sirayla isler, ic durumunu gunceller, sonunda 3 sayiyi (direksiyon, gaz, fren) soyler.
                  (13 Kasim, makale karsilastirmasi) Dort secenek, --hucre ile secilir:
                    cfc  : projenin "liquid" agi (varsayilan; eski modellerle birebir ayni)
                    lstm : klasik LSTM, dt'yi ek girdi olarak alir (adil karsilastirma: ayni bilgi herkeste var)
                    gru  : klasik GRU, dt'yi ek girdi olarak alir
                    yok  : hafizasiz kontrol: yalnizca son kareye bakan tek katman (hafiza gerekiyor mu?)
                  Hucrenin ozniteligi her durumda `self.cfc` adini tasir: eski kayitli modeller (cfc.*) aynen yuklenir,
                  parametre raporu ve diger scriptler degismeden calisir.
"""
import torch
import torch.nn as nn
from ncps.torch import CfC

HUCRELER = ("cfc", "lstm", "gru", "yok")


class Goz(nn.Module):
    """Gorsel kodlayici: (N, 3, 128, 224) -> (N, 64)"""

    def __init__(self, cikis=64, genislik=1.0):
        super().__init__()

        def blok(giris, cikis_, k, s):
            return nn.Sequential(nn.Conv2d(giris, cikis_, k, s, k // 2, bias=False),
                                 nn.BatchNorm2d(cikis_), nn.ReLU(inplace=True))

        # genislik (9 Kasim, T3.1): her katmandaki filtre sayisinin carpani. 1.0 = eski model (birebir ayni).
        c = [max(8, int(round(n * genislik))) for n in (24, 36, 48, 64, 64)]
        self.katmanlar = nn.Sequential(
            blok(3, c[0], 5, 2),     # 128x224 -> 64x112   kenar, renk gibi basit desenler
            blok(c[0], c[1], 5, 2),  # -> 32x56            serit cizgisi parcalari
            blok(c[1], c[2], 3, 2),  # -> 16x28            yol kenari, arac gibi sekiller
            blok(c[2], c[3], 3, 2),  # -> 8x14             "yol saga kivriliyor" gibi buyuk resim
            blok(c[3], c[4], 3, 1),
        )
        # 8x14'luk haritayi 2x2'lik bir izgaraya ortaliyoruz (tek sayiya degil): boylece
        # "kivrim solda mi sagda mi, yakinda mi uzakta mi" gibi KONUM bilgisi kaybolmaz.
        # (Sabit boyutlu havuzlama: ONNX/TensorRT ile uyumlu.)
        self.havuz = nn.AvgPool2d(kernel_size=(4, 7), stride=(4, 7))
        self.ozet = nn.Sequential(nn.Flatten(), nn.Linear(c[4] * 2 * 2, cikis), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.ozet(self.havuz(self.katmanlar(x)))


class SurucuModeli(nn.Module):
    def __init__(self, arac_ozellik=4, goz_boyut=64, birlesik=128, cfc_birim=64, goz_genislik=1.0, dropout=0.0,
                 hucre="cfc"):
        super().__init__()
        if hucre not in HUCRELER:
            raise ValueError(f"hucre {hucre!r} taninmiyor; secenekler: {HUCRELER}")
        self.hucre_tipi = hucre
        self.goz = Goz(goz_boyut, goz_genislik)
        # dropout (13 Kasim): birlestirme katmanindan sonra. 0 = kapali (eski model, birebir ayni; Dropout'un
        # parametresi olmadigi icin eski kayitli modeller de aynen yuklenir).
        self.birlestir = nn.Sequential(nn.Linear(2 * goz_boyut + arac_ozellik, birlesik), nn.ReLU(inplace=True),
                                       nn.Dropout(dropout))
        # HUCRE (ozniteligin adi her durumda self.cfc; aciklama dosya basinda).
        if hucre == "cfc":
            # CfC: kapali formlu surekli zamanli (closed-form continuous-time) liquid ag hucresi.
            # return_sequences=True: her adimin durumu alinir; normal kullanimda sonuncusu kullanilir (eskiyle ayni
            # sonuc), egitimde istenirse butun adimlarin tahmini de alinabilir (turev kaybi icin).
            # Zaman: forward'a verilen dt (adim birimi) CfC'ye `timespans` olarak gecer; verilmezse 1.0 (eski davranis).
            self.cfc = CfC(birlesik, cfc_birim, batch_first=True, return_sequences=True)
        elif hucre == "lstm":
            # dt-1 ek girdi (normal ornekleme = 0; kare eksikse > 0). Girdi boyutu bu yuzden birlesik + 1.
            self.cfc = nn.LSTM(birlesik + 1, cfc_birim, batch_first=True)
        elif hucre == "gru":
            self.cfc = nn.GRU(birlesik + 1, cfc_birim, batch_first=True)
        else:  # "yok": hafizasiz, her kareye ayri ayri uygulanan tek katman; son kare karari verir
            self.cfc = nn.Sequential(nn.Linear(birlesik, cfc_birim), nn.ReLU(inplace=True))
        self.karar = nn.Linear(cfc_birim, 3)

    def _cikis(self, y):
        direksiyon = torch.tanh(y[..., 0:1])        # -1..+1
        gaz_fren = torch.sigmoid(y[..., 1:3])       # 0..1
        return torch.cat([direksiyon, gaz_fren], dim=-1)

    def _hucre(self, x, dt):
        """x: (B, T, birlesik), dt: (B, T) adim biriminde -> (B, T, cfc_birim)"""
        if self.hucre_tipi == "cfc":
            # ncps'in CfC sarmalayicisi toplu (B>1) timespans'i yanlis sekilde isliyor (ts (B,) ile (B, birim) carpilamiyor).
            # Bu yuzden ayni hesabi kendimiz adim adim yapiyoruz: hucreye ts (B, 1) olarak verilir.
            # dt'nin hepsi 1 iken sonuc, sarmalayicinin varsayilan yoluyla (ts=1.0) birebir aynidir (hucre_test.py bunu kontrol eder).
            B = x.shape[0]
            hucre, fc = self.cfc.rnn_cell, getattr(self.cfc, "fc", None)
            durum = x.new_zeros(B, self.cfc.state_size)
            cikislar = []
            for t in range(x.shape[1]):
                cikis, durum = hucre(x[:, t], durum, dt[:, t:t + 1].to(x.dtype))
                cikislar.append(fc(cikis) if fc is not None else cikis)
            h = torch.stack(cikislar, dim=1)
        elif self.hucre_tipi in ("lstm", "gru"):
            h, _ = self.cfc(torch.cat([x, (dt - 1.0).unsqueeze(-1).to(x.dtype)], dim=-1))
        else:
            h = self.cfc(x)
        return h

    def forward(self, goruntu, arac, dizi=False, dt=None):
        """dizi=False: (B, 3) son karenin tahmini (sozlesme). dizi=True: (B, T, 3) penceredeki her karenin tahmini
        (k. adim yalnizca ilk k kareyi gormustur; son adim normal tahminle birebir aynidir).
        dt: (B, T) kareler arasi sure, adim biriminde (bkz. dosya basi). None = hepsi 1.0."""
        B, T, K, C, H, W = goruntu.shape
        ozet = self.goz(goruntu.reshape(B * T * K, C, H, W))           # tum kareleri tek seferde
        ozet = ozet.reshape(B, T, K * ozet.shape[-1])                   # (B, T, 128): genis+dar yan yana
        x = self.birlestir(torch.cat([ozet, arac], dim=-1))             # (B, T, 128)
        if dt is None:
            dt = torch.ones(B, T, device=x.device, dtype=x.dtype)
        h = self._hucre(x, dt)                                          # (B, T, cfc_birim): her adimin durumu
        if dizi:
            return self._cikis(self.karar(h))                           # (B, T, 3)
        return self._cikis(self.karar(h[:, -1]))                        # (B, 3): son adim


MIMARI_VARSAYILAN = {"goz_boyut": 64, "birlesik": 128, "cfc_birim": 64, "goz_genislik": 1.0, "dropout": 0.0,
                     "hucre": "cfc"}


def model_kur(ea, arac_ozellik):
    """Kayitli modelin egitim ayarlarindan (checkpoint['args']) ayni mimariyi kurar. Eski modellerde bu ayarlar
    yoktur -> varsayilanlar (eski mimari) kullanilir. Butun degerlendirme scriptleri modeli bununla kurar."""
    m = {k: ea.get(k, v) for k, v in MIMARI_VARSAYILAN.items()}
    return SurucuModeli(arac_ozellik=arac_ozellik, goz_boyut=int(m["goz_boyut"]), birlesik=int(m["birlesik"]),
                        cfc_birim=int(m["cfc_birim"]), goz_genislik=float(m["goz_genislik"]),
                        dropout=float(m.get("dropout", 0.0) or 0.0), hucre=str(m.get("hucre") or "cfc"))


def parametre_raporu(model):
    """Her parcanin kac 'ayarlanabilir sayi' (parametre) icerdigini dondurur.
    ("CfC (liquid cekirdek)" anahtari eski scriptlerle uyum icin korunur; hucre LSTM/GRU/yok olsa da onu sayar.)"""
    say = lambda m: sum(p.numel() for p in m.parameters())
    return {"goz (gorsel kodlayici)": say(model.goz), "birlestirme": say(model.birlestir),
            "CfC (liquid cekirdek)": say(model.cfc), "karar katmani": say(model.karar), "TOPLAM": say(model)}
