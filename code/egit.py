"""
FLUIDCAR - egit.py : Davranissal klonlama egitimi (model.py'deki modeli egitir)

Calistirma (Spark'ta, venv acikken):
    python egit.py --veri ~/fluidcar/data_v2                 # tam egitim (30 tur)
    python egit.py --veri ~/fluidcar/data_v2 --deneme        # 2-3 dakikalik "kod calisiyor mu" denemesi
    python egit.py --arac yok                                # model SADECE kamerayi gorur (kopya imkani yok)
    python egit.py --arac hiz                                # kamera + sadece hiz
    python egit.py --ileri 5                                 # 0.5 sn SONRAKI karari tahmin et (sensorler cevabi veremez)

Ciktilar (--cikti klasorunde, her calistirma icin tarihli alt klasor):
    en_iyi_model.pt   : secim puani en dusuk turdaki model (--secim birlesik: direksiyon + pedallar; dir: sadece direksiyon)
    model.onnx        : ayni model, ortak dosya bicimi (Jetson/TensorRT icin)
    gunluk.csv        : her turun sayilari
    ogrenme_egrisi.png, test_direksiyon.png : grafikler
"""
import argparse, csv, json, math, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SurucuModeli, parametre_raporu, model_kur  # noqa: E402

# CARLA'da direksiyon -1..+1 arasidir; +1, on tekerleklerin en fazla donebildigi aciya karsilik gelir.
# Seat Leon'da +1 = ic tekerlek 70 der (4 Kasim'da olculdu). "x70" olcusu = direksiyon farki x 70 (ikincil olcu).
MAKS_DIREKSIYON_DERECE = 70.0
# TEKERLEK ACISI (4 Kasim 2026, direksiyon_aci_olc.py ile CARLA'da olculdu, vehicle.seat.leon):
#  - Direksiyon +1 = ic tekerlek 70 der, dis tekerlek 48 der (Ackermann). Arac dinamiginde "tekerlek acisi" = iki on
#    tekerlegin ortalamasi (bisiklet modeli); gercek aracta CAN'deki simit acisi / direksiyon orani da bunu verir.
#  - CARLA hizlandikca direksiyonu kisar (steering_curve): 0 km/h x1.0, 20 x0.9, 60 x0.8, 120 x0.7.
# tekerlek_acisi() bu ikisini birlikte uygular. Birincil olcu (on kayit); "x70" ikincil olarak raporlanir.
STEERING_CURVE_KMH = ([0.0, 20.0, 60.0, 120.0], [1.0, 0.9, 0.8, 0.7])
TEKER_ORT_TABLO = ([0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 16.294, 30.980, 44.979, 58.976])   # etkin direksiyon -> ort. derece


def tekerlek_acisi(direksiyon, hiz_kmh):
    """Direksiyon komutu (-1..+1) ve hiz (km/h) -> iki on tekerlegin gercek ortalama acisi (derece, isaretli)."""
    d = np.asarray(direksiyon, dtype=np.float64)
    etkin = np.clip(d * np.interp(np.asarray(hiz_kmh, dtype=np.float64), *STEERING_CURVE_KMH), -1.0, 1.0)
    return np.sign(etkin) * np.interp(np.abs(etkin), *TEKER_ORT_TABLO)
# ISINMA (30 Ekim): her oturumun ilk 8 saniyesi kullanilmaz. Sebep: CARLA araci bazen kavsagin ortasinda baslatiyor ve
# ogretmen ilk 5-8 sn rotasina girmek icin direksiyonu sert kiriyor (~50 derece). Bu an ne kameradan ne komuttan
# tahmin edilebilir; testte orneklerin %2'si ama hatanin ~%50'si buydu. (Eski deger 1.0 idi: --isinma 1 ile ayni sonuc.)
ISINMA_SN = 8.0
# UZMAN HATASI FILTRESI (5 Kasim): BehaviorAgent yeni hedef aldiginda bazen direksiyonu sonuna kadar kirip kaldirima
# cikiyor ya da kavsak ortasinda yarim tur atiyor (gelistirme setinde orneklerin %0,6'si, hatanin ~%58'i). Kural tamamen
# otomatik ve sadece uzmanin kendi direksiyonuna bakar (model ciktisina bakmaz): |direksiyon| >= 0.75 ayni yonde en az
# 3 kayit (0,3 sn) surerse, o bolum ve oncesi/sonrasi 2 sn (20 kayit) valid=0 sayilir. Serit degisimi kuraliyla ayni mantik.
UZMAN_DOYGUN_ESIK, UZMAN_DOYGUN_MIN, UZMAN_PAY = 0.75, 3, 20


def uzman_hata_maskesi(direksiyon):
    """Uzmanin direksiyonu doygun (sonuna kadar kirilmis) oldugu bolumleri ve +-2 sn cevresini True isaretler."""
    d = np.asarray(direksiyon, dtype=np.float64)
    n, m, i = len(d), np.zeros(len(d), dtype=bool), 0
    while i < n:
        if abs(d[i]) >= UZMAN_DOYGUN_ESIK:
            j = i
            while j + 1 < n and abs(d[j + 1]) >= UZMAN_DOYGUN_ESIK and (d[j + 1] > 0) == (d[i] > 0):
                j += 1
            if j - i + 1 >= UZMAN_DOYGUN_MIN:
                m[max(0, i - UZMAN_PAY): min(n, j + UZMAN_PAY + 1)] = True
            i = j + 1
        else:
            i += 1
    return m
DONUS_ESIK = 0.10         # |direksiyon| > 0.10 ise "donus karesi"
CIKIS_ADLARI = ["direksiyon", "gaz", "fren"]
KAYIP_AGIRLIK = torch.tensor([2.0, 1.0, 1.0])   # direksiyon bizim icin en onemli cikti
# Arac bilgisi sutunlari (gercek aracta CAN + IMU'dan gelecek). Hangilerinin modele verilecegi --arac ile secilir.
ARAC_SUTUNLARI = ["hiz", "ivme_x", "ivme_y", "gyro"]
# YON KOMUTU (29 Ekim): surucunun bir sonraki manevrasi (gercek aracta sinyal kolu / navigasyon).
# log.csv'deki 'komut' (0 SERIT, 1 SOL, 2 SAG, 3 DUZ, -1 bilinmiyor) 4 sutunluk "bir-sicak" (one-hot) olarak verilir.
# Hepsi 0 = "bilinmiyor" (sinyal verilmedi). --arac icinde 'komut' yazilinca bu 4 sutun birlikte eklenir.
KOMUT_SUTUNLARI = ["komut_serit", "komut_sol", "komut_sag", "komut_duz"]
TUM_SUTUNLAR = ARAC_SUTUNLARI + KOMUT_SUTUNLARI


def arg_parse():
    p = argparse.ArgumentParser(description="FLUIDCAR davranissal klonlama egitimi")
    p.add_argument("--veri", default=os.path.expanduser("~/fluidcar/data_v2"))
    p.add_argument("--cikti", default=os.path.expanduser("~/fluidcar/sonuclar"))
    p.add_argument("--tur", type=int, default=30, help="epoch sayisi (veri setinin uzerinden kac kez gecilecek)")
    p.add_argument("--batch", type=int, default=64, help="her adimda kac ornek birlikte gosterilir")
    p.add_argument("--lr", type=float, default=1e-3, help="ogrenme hizi: her adimda ayarlar ne kadar degistirilir")
    p.add_argument("--pencere", type=int, default=10, help="modele verilen gecmis kare sayisi (10 kare = 1 sn)")
    p.add_argument("--duran_oran", type=float, default=0.2, help="duran karelerin her turda kullanilan orani")
    p.add_argument("--deneme", action="store_true", help="kucuk veriyle 2 turluk hizli kontrol")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--secim", choices=["birlesik", "dir"], default="birlesik",
                   help="en iyi tur nasil secilsin: 'birlesik' = direksiyon + pedallar birlikte (taban cizgisine gore), "
                        "'dir' = sadece direksiyon (13 Ekim'e kadarki eski yontem)")
    p.add_argument("--arac", default="hiz,ivme_x,ivme_y,gyro",
                   help="modele verilecek arac sinyalleri, virgulle: hiz, ivme_x, ivme_y, gyro, komut | 'yok' = hicbiri (sadece kamera)")
    p.add_argument("--komut_birak", type=float, default=0.3,
                   help="(sadece --arac icinde komut varsa) egitimde orneklerin bu kadarinda komut 'bilinmiyor' gosterilir: "
                        "surucunun sinyal vermeyi unuttugu durumlara hazirlik")
    p.add_argument("--ileri", type=int, default=0,
                   help="kac kayit SONRAKI karari tahmin et (0 = su an, 5 = 0.5 sn sonra). >0 iken sensorler cevabi kopyalayamaz")
    # MIMARI (9 Kasim, T3.1 mimari arama). Varsayilanlar = eski model (birebir ayni).
    p.add_argument("--cfc_birim", type=int, default=64, help="CfC (liquid cekirdek) noron sayisi")
    p.add_argument("--hucre", choices=["cfc", "lstm", "gru", "yok"], default="cfc",
                   help="(13 Kasim, makale) hafiza hucresi: cfc (varsayilan, eski model) | lstm | gru | yok (hafizasiz kontrol). --cfc_birim hucrenin gizli boyutu (lstm/gru icin parametre esitlemeye gore secilir)")
    p.add_argument("--birlesik", type=int, default=128, help="kamera + arac birlestirme katmani genisligi (CfC girdisi)")
    p.add_argument("--goz_genislik", type=float, default=1.0, help="kamera kodlayicisindaki filtre sayisi carpani")
    p.add_argument("--goz_boyut", type=int, default=64, help="her kameranin ozet vektoru boyutu")
    p.add_argument("--donus_agirlik", type=float, default=0.0,
                   help="(6 Kasim) direksiyon hatasinin agirligi = 1 + k * |uzman direksiyonu|. 0 = kapali (eski davranis). "
                        "Donuslerde az cevirmeye karsi: ortalama kare hata modeli 'ortalamaya' ceker")
    # DUZENLILESTIRME VE ISIK ARTIRIMI (13 Kasim, deneyler18). Varsayilanlar = eski davranis.
    p.add_argument("--dropout", type=float, default=0.0,
                   help="birlestirme katmanindan sonra dropout orani (0 = kapali)")
    p.add_argument("--isik_artirim", action="store_true",
                   help="guclu isik artirimi: rastgele gama (0.5-2), karartma (0.3x'e kadar), parlama/solma. "
                        "Tunel girisi, gece ve gunes parlamasi icin (GA T3.2 domain randomisation)")
    p.add_argument("--turev_agirlik", type=float, default=0.0,
                   help="turev kaybi agirligi: penceredeki son karelerde modelin direksiyon DEGISIMI uzmaninkine uysun "
                        "(tek kare sicramalarina ve donus basinda gec kalmaya karsi). 0 = kapali")
    p.add_argument("--turev_kare", type=int, default=4, help="turev kaybinin bakacagi son kare sayisi")
    ortak_argumanlar(p)
    return p.parse_args()


def ortak_argumanlar(p):
    """egit / golge_degerlendir / kavsak_analiz ayni veri kurallarini kullansin diye ortak ayarlar."""
    p.add_argument("--isinma", type=float, default=ISINMA_SN,
                   help=f"her oturumun ilk kac saniyesi kullanilmasin (varsayilan {ISINMA_SN:g}; 30 Ekim oncesi 1)")
    p.add_argument("--komut_ham", action="store_true",
                   help="yon komutunu log.csv'deki gibi kullan (30 Ekim oncesi). Varsayilan: donus komutu kavsaktan "
                        "cikana kadar tutulur (bkz. komut_tut)")
    p.add_argument("--uzman_ham", action="store_true",
                   help="uzman hatasi filtresini KAPAT (5 Kasim oncesi). Varsayilan: doygun direksiyon bolumleri "
                        "+-2 sn valid=0 sayilir (bkz. uzman_hata_maskesi)")


def komut_tut(komut, kavsak):
    """DONUS KOMUTUNU KAVSAK BITENE KADAR TUT (30 Ekim).
    veri_topla.py komutu ogretmenin rotasindan okur; donusun sonunda arac hala kavsaktayken komut erkenden
    SERIT'e (0) donuyor. Gercekte surucu sinyali donus bitince kapatir. Bu yuzden: arac kavsaktaysa ve
    komut SOL/SAG/DUZ'den SERIT'e dustuyse, kavsaktan cikana kadar onceki komut kalir.
    Kavsaga SERIT ile girilmisse dokunulmaz. -1 (bilinmiyor) degismez."""
    k = np.asarray(komut).copy()
    for i in range(1, len(k)):
        if k[i] == 0 and kavsak[i] == 1 and k[i - 1] in (1, 2, 3):
            k[i] = k[i - 1]
    return k


def arac_secimi(metin):
    """'hiz,gyro' gibi bir metni sutun adlari listesine cevirir. 'yok' -> bos liste."""
    if metin.strip().lower() == "yok":
        return []
    adlar = []
    for a in [a.strip() for a in metin.split(",") if a.strip()]:
        if a == "komut":
            adlar += KOMUT_SUTUNLARI                     # 'komut' = 4 sutunluk yon bilgisi
        elif a in TUM_SUTUNLAR:
            adlar.append(a)
        else:
            sys.exit(f"--arac icinde bilinmeyen sinyal: {a}. Gecerli olanlar: {', '.join(ARAC_SUTUNLARI)}, komut veya 'yok'")
    return adlar


def arac_etiketi(adlar):
    """Klasor adi / tablo icin kisa yazim: 4 komut sutunu tek 'komut' olarak gosterilir."""
    kisa = [a for a in adlar if a not in KOMUT_SUTUNLARI]
    if any(a in KOMUT_SUTUNLARI for a in adlar):
        kisa.append("komut")
    return kisa


def arac_sec(arac, adlar):
    """(n, 8) arac bilgisinden (4 sinyal + 4 komut) secilen sutunlari alir. Hicbiri secilmediyse tek bir SIFIR
    sutunu verir: model sozlesmesi (arac girdisi var) bozulmasin diye; sifir hicbir bilgi tasimaz."""
    if not adlar:
        return np.zeros((len(arac), 1), dtype=np.float32)
    if any(a in KOMUT_SUTUNLARI for a in adlar) and not arac[:, len(ARAC_SUTUNLARI):].any():
        sys.exit("Model 'komut' kullaniyor ama bu oturumda yon komutu yok (log.csv'de 'komut' sutunu yok). "
                 "28 Ekim sonrasi veri_topla.py ile toplanmis veri gerekli (data_v5, data_test_v5, data_test_kavsak).")
    return np.ascontiguousarray(arac[:, [TUM_SUTUNLAR.index(a) for a in adlar]])


# ============================================================ 1) VERIYI YUKLE
def oturum_yukle(klasor, tut=True, uzman_filtre=True):
    """Bir oturumun CSV'sini ve tum goruntulerini okur. tut=True: donus komutu kavsak bitene kadar tutulur (komut_tut).
    Goruntuler ilk seferde PNG'lerden okunup 'goruntu_onbellek.npy' olarak kaydedilir; sonraki seferler aninda yuklenir."""
    with open(os.path.join(klasor, "log.csv"), newline="") as f:
        satirlar = list(csv.DictReader(f))
    s = {k: np.array([float(r[k]) for r in satirlar], dtype=np.float32) for k in satirlar[0]}
    n = len(satirlar)

    onbellek = os.path.join(klasor, "goruntu_onbellek.npy")
    if os.path.exists(onbellek):
        img = np.load(onbellek, mmap_mode="r")
    else:
        def oku(i):
            ad = f"{int(s['idx'][i]):06d}.png"
            return [cv2.cvtColor(cv2.imread(os.path.join(klasor, k, ad)), cv2.COLOR_BGR2RGB) for k in ("wide", "narrow")]
        with ThreadPoolExecutor(max_workers=16) as ex:
            kareler = list(ex.map(oku, range(n)))
        img = np.stack([np.stack(k) for k in kareler])          # (n, 2, H, W, 3) uint8
        np.save(onbellek, img)
    assert img.shape[0] == n, f"{klasor}: goruntu sayisi CSV ile tutmuyor"

    # Arac bilgisi (gercek aracta CAN + IMU'dan gelecek). Kabaca -1..+1 araligina olceklenir.
    arac = np.stack([s["speed_kmh"] / 30.0, s["acc_x"] / 10.0, s["acc_y"] / 10.0, s["gyro_z"]], axis=1)
    komut = np.zeros((n, len(KOMUT_SUTUNLARI)), dtype=np.float32)       # eski veride komut yok -> hep "bilinmiyor"
    if "komut" in s:
        k = s["komut"].astype(np.int64)
        if tut and "kavsak" in s:
            k = komut_tut(k, s["kavsak"].astype(np.int64))
        bilinen = (k >= 0) & (k < len(KOMUT_SUTUNLARI))
        komut[np.where(bilinen)[0], k[bilinen]] = 1.0
    arac = np.concatenate([arac, komut], axis=1)                        # (n, 8)
    hedef = np.stack([s["steer"], s["throttle"], s["brake"]], axis=1)
    valid = s["valid"] > 0.5
    if uzman_filtre:
        valid = valid & ~uzman_hata_maskesi(s["steer"])
    return {"img": img, "arac": arac.astype(np.float32), "hedef": hedef.astype(np.float32),
            "valid": valid, "sim_t": s["sim_t"], "hiz": s["speed_kmh"]}


def pencereler(otr, T, ofset, ileri=0, isinma=None):
    """Kullanilabilir ornekleri bulur. Bir ornek = son T kare. Ornek, SON karesinin global sirasiyla temsil edilir.
    Kural (teknik belgedeki gibi): penceredeki T karenin HEPSI gecerli (valid=1) olmali ve isinma suresi bitmis olmali.
    ileri > 0 ise cevabi istenen kare (son kare + ileri) ve aradaki kareler de gecerli olmali."""
    v = otr["valid"] & (otr["sim_t"] >= (ISINMA_SN if isinma is None else isinma))
    L = T + ileri
    gecerli_say = np.convolve(v.astype(np.int32), np.ones(L, dtype=np.int32), mode="full")[:len(v)]
    sonlar = np.where(gecerli_say == L)[0] - ileri              # T(+ileri) kare boyunca hep gecerli; girdinin son karesi
    duran = otr["hiz"][sonlar] < 1.0
    return sonlar + ofset, duran


def veri_hazirla(args, cihaz):
    with open(os.path.join(args.veri, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    train_ad, val_ad = split["train"], split["val"]
    if args.deneme:
        train_ad = train_ad[:2]
    t0 = time.time()
    hepsi = {"img": [], "arac": [], "hedef": []}
    idx = {"train": [], "val": []}
    duran = {"train": [], "val": []}
    ofset = 0
    secilen = arac_secimi(args.arac)
    for grup, adlar in (("train", train_ad), ("val", val_ad)):
        for ad in adlar:
            print(f"  yukleniyor: {ad} ({grup})", flush=True)
            otr = oturum_yukle(os.path.join(args.veri, ad), tut=not args.komut_ham, uzman_filtre=not args.uzman_ham)
            otr["arac"] = arac_sec(otr["arac"], secilen)                    # sadece secilen arac sinyalleri
            sonlar, d = pencereler(otr, args.pencere, ofset, args.ileri, args.isinma)
            idx[grup].append(sonlar); duran[grup].append(d)
            for k in hepsi:
                hepsi[k].append(np.asarray(otr[k]))
            ofset += len(otr["arac"])
    D = {
        "img": torch.from_numpy(np.concatenate(hepsi["img"])).to(cihaz),      # uint8, hepsi bellekte
        "arac": torch.from_numpy(np.concatenate(hepsi["arac"])).to(cihaz),
        "hedef": torch.from_numpy(np.concatenate(hepsi["hedef"])).to(cihaz),
        "ileri": args.ileri,       # cevap, girdinin son karesinden kac kare sonraki karar
        "komut_idx": [i for i, a in enumerate(secilen) if a in KOMUT_SUTUNLARI],   # arac girdisinde komut sutunlari
        "komut_birak": getattr(args, "komut_birak", 0.0),
    }
    for g in idx:
        idx[g] = np.concatenate(idx[g]); duran[g] = np.concatenate(duran[g])
    if args.deneme:
        idx["train"], duran["train"] = idx["train"][::4], duran["train"][::4]
        idx["val"], duran["val"] = idx["val"][::4], duran["val"][::4]
    gb = D["img"].numel() / 1e9
    print(f"  {len(D['img'])} kare yuklendi ({gb:.1f} GB), {time.time()-t0:.0f} sn")
    print(f"  egitim ornegi: {len(idx['train'])} (bunlarin %{100*duran['train'].mean():.0f}'i duran arac) | "
          f"test ornegi: {len(idx['val'])}  [test oturumu: {', '.join(val_ad)}]")
    return D, idx, duran


def yigin_al(D, sonlar, T, artir=False, dizi_hedef=False):
    """Bir yigin (batch) olusturur: her ornegin son T karesinin goruntusu + arac bilgisi + son karenin hedefi.
    dizi_hedef=True: hedef (B, T, 3) olur (penceredeki her karenin hedefi; turev kaybi icin)."""
    sonlar = torch.as_tensor(sonlar, device=D["img"].device)
    kare = sonlar[:, None] + torch.arange(-T + 1, 1, device=sonlar.device)[None, :]      # (B, T)
    g = D["img"][kare].permute(0, 1, 2, 5, 3, 4).float() / 255.0                     # (B, T, 2, 3, H, W)
    if artir:
        # VERI ARTIRIMI (domain randomisation): her ornege rastgele parlaklik/kontrast degisimi.
        # Model "bu ortamin isigi" yerine yolun kendisine bakmayi ogrensin diye.
        B = g.shape[0]
        parlak = torch.empty(B, 1, 1, 1, 1, 1, device=g.device).uniform_(0.7, 1.3)
        kontrast = torch.empty(B, 1, 1, 1, 1, 1, device=g.device).uniform_(0.8, 1.2)
        ort = g.mean(dim=(3, 4, 5), keepdim=True)
        g = ((g - ort) * kontrast + ort) * parlak
        if D.get("isik_artirim"):
            # GUCLU ISIK ARTIRIMI (13 Kasim): ornegin tamami (iki kamera, T kare) ayni degisimi alir.
            #  - gama 0.5-2.0: golgeleri acar/kapatir (karanlik tunel, gece)
            #  - karartma: orneklerin %30'u 0.3-0.7 kat karartilir (tunel girisi)
            #  - parlama/solma: orneklerin %20'si beyaza dogru solar (gunes parlamasi, sis)
            sek = (B, 1, 1, 1, 1, 1)
            gama = torch.exp(torch.empty(sek, device=g.device).uniform_(math.log(0.5), math.log(2.0)))
            g = g.clamp(1e-4, 1).pow(gama)
            karart = torch.where(torch.rand(sek, device=g.device) < 0.3,
                                 torch.empty(sek, device=g.device).uniform_(0.3, 0.7), torch.ones(sek, device=g.device))
            g = g * karart
            sol = torch.where(torch.rand(sek, device=g.device) < 0.2,
                              torch.empty(sek, device=g.device).uniform_(0.2, 0.5), torch.zeros(sek, device=g.device))
            g = g * (1 - sol) + sol
        g = (g + 0.02 * torch.randn_like(g)).clamp(0, 1)
    a = D["arac"][kare]                                                              # (B, T, arac) yeni bir kopya
    if artir and D.get("komut_idx") and D.get("komut_birak", 0) > 0:
        # KOMUT BIRAKMA: orneklerin bir kisminda yon komutu "bilinmiyor" (hepsi 0) gosterilir.
        # Model hem komutla hem komutsuz (surucu sinyal vermeyi unuttugunda) surmeyi ogrensin diye.
        birak = torch.rand(a.shape[0], device=a.device) < D["komut_birak"]
        ki = torch.as_tensor(D["komut_idx"], device=a.device)
        a[birak.nonzero(as_tuple=True)[0][:, None, None], torch.arange(a.shape[1], device=a.device)[None, :, None], ki[None, None, :]] = 0.0
    if dizi_hedef:
        return g, a, D["hedef"][kare + D.get("ileri", 0)]                               # (B, T, 3)
    return g, a, D["hedef"][sonlar + D.get("ileri", 0)]


# ============================================================ 2) OLCUM (TEST)
@torch.no_grad()
def degerlendir(model, D, sonlar, T, batch=256):
    """Modele HIC GORMEDIGI test oturumunu surdurur; tahminleri gercekle kiyaslar."""
    model.eval()
    tahmin, gercek = [], []
    for i in range(0, len(sonlar), batch):
        g, a, h = yigin_al(D, sonlar[i:i + batch], T)
        tahmin.append(model(g, a).float().cpu()); gercek.append(h.float().cpu())
    p, y = torch.cat(tahmin).numpy(), torch.cat(gercek).numpy()
    rmse = np.sqrt(((p - y) ** 2).mean(axis=0))                 # her cikti icin ortalama hata (RMSE)
    donus = np.abs(y[:, 0]) > DONUS_ESIK
    rmse_donus = float(np.sqrt(((p[donus, 0] - y[donus, 0]) ** 2).mean())) if donus.any() else float("nan")
    return {"dir_derece": float(rmse[0] * MAKS_DIREKSIYON_DERECE),
            "dir_donus_derece": rmse_donus * MAKS_DIREKSIYON_DERECE,
            "gaz_yuzde": float(rmse[1] * 100), "fren_yuzde": float(rmse[2] * 100),
            "tahmin": p, "gercek": y}


def taban_cizgisi(D, idx):
    """KARSILASTIRMA ICIN: hicbir sey ogrenmemis 'aptal' bir model ne kadar hata yapardi?
    Direksiyon icin 'hep duz git' (0), gaz/fren icin 'hep egitimdeki ortalamayi soyle'."""
    k = D.get("ileri", 0)
    y_tr = D["hedef"][torch.as_tensor(idx["train"] + k, device=D["hedef"].device)].float().cpu().numpy()
    y = D["hedef"][torch.as_tensor(idx["val"] + k, device=D["hedef"].device)].float().cpu().numpy()
    tahmin = np.tile(np.array([0.0, y_tr[:, 1].mean(), y_tr[:, 2].mean()], dtype=np.float32), (len(y), 1))
    rmse = np.sqrt(((tahmin - y) ** 2).mean(axis=0))
    donus = np.abs(y[:, 0]) > DONUS_ESIK
    return {"dir_derece": float(rmse[0] * MAKS_DIREKSIYON_DERECE),
            "dir_donus_derece": float(np.sqrt((y[donus, 0] ** 2).mean()) * MAKS_DIREKSIYON_DERECE),
            "gaz_yuzde": float(rmse[1] * 100), "fren_yuzde": float(rmse[2] * 100)}


# ============================================================ 3) GRAFIKLER VE DISA AKTARMA
def grafikler(gunluk, son_test, klasor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    turlar = [g["tur"] for g in gunluk]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(turlar, [g["egitim_kaybi"] for g in gunluk], "o-")
    ax[0].set_title("Egitim kaybi (dusmesi = model ogreniyor)"); ax[0].set_xlabel("tur"); ax[0].set_yscale("log")
    ax[1].plot(turlar, [g["dir_derece"] for g in gunluk], "o-", label="tum test")
    ax[1].plot(turlar, [g["dir_donus_derece"] for g in gunluk], "s-", label="sadece donusler")
    ax[1].axhline(gunluk[0]["taban_dir"], color="gray", ls="--", label="'hep duz git' taban cizgisi")
    ax[1].axhline(2.0, color="green", ls=":", label="proje hedefi (2 derece)")
    ax[1].set_title("Test direksiyon hatasi (derece)"); ax[1].set_xlabel("tur"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(klasor, "ogrenme_egrisi.png"), dpi=110); plt.close(fig)

    p, y = son_test["tahmin"], son_test["gercek"]
    n = min(1500, len(y))
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for k in range(3):
        ax[k].plot(y[:n, k], label="ogretmen (gercek)", lw=1.5)
        ax[k].plot(p[:n, k], label="model (tahmin)", lw=1.0, alpha=0.8)
        ax[k].set_ylabel(CIKIS_ADLARI[k]); ax[k].legend(loc="upper right")
    ax[2].set_xlabel("test oturumundaki ornek sirasi (10 ornek = 1 saniye)")
    fig.suptitle("Test oturumu: modelin tahmini ile ogretmenin gercek hareketi")
    fig.tight_layout(); fig.savefig(os.path.join(klasor, "test_direksiyon.png"), dpi=100); plt.close(fig)


def onnx_aktar(model, D, sonlar, T, yol):
    model.eval()
    g, a, _ = yigin_al(D, sonlar[:1], T)
    try:
        import warnings
        with warnings.catch_warnings():                # disa aktarmanin teknik uyarilari ekrani doldurmasin
            warnings.simplefilter("ignore")
            torch.onnx.export(model.float(), (g, a), yol, input_names=["goruntu", "arac"],
                              output_names=["direksiyon_gaz_fren"], opset_version=17, dynamo=False)
        return f"ONNX kaydedildi: {yol} ({os.path.getsize(yol)/1024:.0f} KB)"
    except Exception as e:                       # ONNX disa aktarma egitimi bozmasin
        return f"ONNX disa aktarilamadi (egitim sonucu etkilenmez): {type(e).__name__}: {str(e)[:200]}"


@torch.no_grad()
def hiz_olc(model, D, sonlar, T, tekrar=50):
    """Tek bir ornek icin modelin karar suresi (ms). Projede Jetson hedefi < 10 ms; burasi Spark, sadece fikir verir."""
    model.eval()
    g, a, _ = yigin_al(D, sonlar[:1], T)
    for _ in range(5):
        model(g, a)
    if g.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(tekrar):
        model(g, a)
    if g.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / tekrar * 1000


# ============================================================ 4) EGITIM
def main():
    args = arg_parse()
    if args.deneme:
        args.tur = 2
    random.seed(args.tohum); np.random.seed(args.tohum); torch.manual_seed(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    T = args.pencere

    secilen = arac_secimi(args.arac)
    komutlu = any(a in KOMUT_SUTUNLARI for a in secilen)
    etiket = ("" if secilen == ARAC_SUTUNLARI else "_arac-" + ("-".join(arac_etiketi(secilen)) or "yok")) \
        + (f"_kb{args.komut_birak:g}" if komutlu else "") \
        + (f"_ileri{args.ileri}" if args.ileri else "") \
        + (f"_duran{args.duran_oran:g}" if args.duran_oran != 0.2 else "") \
        + (f"_da{args.donus_agirlik:g}" if args.donus_agirlik else "") \
        + (f"_{args.hucre}" if args.hucre != "cfc" else "") \
        + (f"_cfc{args.cfc_birim}" if args.cfc_birim != 64 else "") \
        + (f"_bir{args.birlesik}" if args.birlesik != 128 else "") \
        + (f"_gz{args.goz_genislik:g}" if args.goz_genislik != 1.0 else "") \
        + (f"_gb{args.goz_boyut}" if args.goz_boyut != 64 else "") \
        + (f"_tur{args.tur}" if args.tur != 30 else "") \
        + (f"_do{args.dropout:g}" if args.dropout else "") \
        + ("_isik" if args.isik_artirim else "") \
        + (f"_tv{args.turev_agirlik:g}" if args.turev_agirlik else "") \
        + (f"_{os.path.basename(os.path.normpath(args.veri))}" if os.path.basename(os.path.normpath(args.veri)) != "data_v2" else "") \
        + ("_birlesik" if args.secim == "birlesik" else "") \
        + (f"_tohum{args.tohum}" if args.tohum != 0 else "") \
        + ("_deneme" if args.deneme else "")
    calisma = datetime.now().strftime("%Y%m%d_%H%M%S") + etiket
    klasor = os.path.join(args.cikti, calisma)
    os.makedirs(klasor, exist_ok=True)
    print(f"[cihaz] {cihaz}" + (f" ({torch.cuda.get_device_name(0)})" if cihaz.type == "cuda" else ""))
    print(f"[cikti] {klasor}")
    print(f"[ayar] arac sinyalleri: {', '.join(arac_etiketi(secilen)) or 'YOK (sadece kamera)'} | "
          f"tahmin: {'su anki karar' if not args.ileri else f'{args.ileri / 10:.1f} sn sonraki karar'}"
          + (f" | yon komutu: orneklerin %{100 * args.komut_birak:.0f}'inde 'bilinmiyor' gosterilir"
             + (" (ham, tutma yok)" if args.komut_ham else ", donus komutu kavsak bitene kadar tutulur") if komutlu else "")
          + f" | isinma: ilk {args.isinma:g} sn kullanilmaz"
          + f" | uzman hatasi filtresi: {'KAPALI' if args.uzman_ham else 'acik'}"
          + (f" | donus agirligi: 1 + {args.donus_agirlik:g} x |direksiyon|" if args.donus_agirlik else ""))
    # Bu modeli kullanacak diger scriptler (surus_testi, golge_degerlendir) ayni girdileri hazirlasin diye:
    with open(os.path.join(klasor, "model_bilgi.json"), "w", encoding="utf-8") as f:
        json.dump({"arac": secilen, "ileri": args.ileri, "pencere": args.pencere,
                   "arac_ozellik": max(1, len(secilen))}, f, indent=2)

    print("[1/4] Veri yukleniyor (ilk seferde PNG'ler okunur, sonra onbellekten hizli gelir)")
    D, idx, duran = veri_hazirla(args, cihaz)
    D["isik_artirim"] = bool(args.isik_artirim)
    if args.dropout or args.isik_artirim or args.turev_agirlik:
        print(f"[ayar] dropout {args.dropout:g} | isik artirimi {'ACIK' if args.isik_artirim else 'kapali'} | "
              f"turev kaybi {args.turev_agirlik:g} (son {args.turev_kare} kare)")

    print("[2/4] Model kuruluyor")
    model = model_kur(vars(args), D["arac"].shape[1]).to(cihaz)
    rapor = parametre_raporu(model)
    for k, v in rapor.items():
        print(f"  {k:<26} {v:>10,} parametre")
    print(f"  proje siniri: CfC cekirdegi <= 2.000.000  ->  {'UYGUN' if rapor['CfC (liquid cekirdek)'] <= 2_000_000 else 'ASILDI'}")

    taban = taban_cizgisi(D, idx)
    print(f"  TABAN CIZGISI ('hep duz git' diyen aptal model): direksiyon {taban['dir_derece']:.2f} derece "
          f"(donuslerde {taban['dir_donus_derece']:.2f}), gaz %{taban['gaz_yuzde']:.1f}, fren %{taban['fren_yuzde']:.1f}")
    print("  -> Modelimiz bu sayilarin ALTINA inerse gercekten bir sey ogrenmis demektir.")

    def puan(t):
        """En iyi turu secmek icin tek sayi. Dusuk = iyi.
        'dir': sadece direksiyon hatasi (derece).
        'birlesik': her hata taban cizgisine bolunur (1.0 = aptal model kadar kotu), sonra
                    direksiyon ile pedallar (gaz+fren ortalamasi) ESIT agirlikla toplanir.
                    Ornek: dir 3.56/5.12=0.70, gaz 25.7/29.5=0.87, fren 16.7/24.7=0.68 -> 0.70 + 0.77 = 1.47"""
        if args.secim == "dir":
            return t["dir_derece"]
        return (t["dir_derece"] / taban["dir_derece"]
                + 0.5 * (t["gaz_yuzde"] / taban["gaz_yuzde"] + t["fren_yuzde"] / taban["fren_yuzde"]))
    print(f"  en iyi tur secimi: {'direksiyon + pedallar (birlesik puan, dusuk = iyi)' if args.secim == 'birlesik' else 'sadece direksiyon'}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    hareketli = idx["train"][~duran["train"]]
    duranlar = idx["train"][duran["train"]]
    adim_tur = math.ceil((len(hareketli) + int(len(duranlar) * args.duran_oran)) / args.batch)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.tur * adim_tur)
    agirlik = KAYIP_AGIRLIK.to(cihaz)

    print(f"[3/4] Egitim: {args.tur} tur x {adim_tur} adim (her adimda {args.batch} ornek)")
    gunluk, en_iyi, son_test = [], float("inf"), None
    for tur in range(1, args.tur + 1):
        t0 = time.time()
        model.train()
        # Her turda: hareketli orneklerin hepsi + duran orneklerin rastgele %20'si, karistirilmis
        secim = np.concatenate([hareketli, np.random.choice(duranlar, int(len(duranlar) * args.duran_oran), replace=False)])
        np.random.shuffle(secim)
        toplam = 0.0
        for i in range(0, len(secim), args.batch):
            if args.turev_agirlik:
                g, a, h_dizi = yigin_al(D, secim[i:i + args.batch], T, artir=True, dizi_hedef=True)
                tahmin_dizi = model(g, a, dizi=True)               # (B, T, 3)
                tahmin, h = tahmin_dizi[:, -1], h_dizi[:, -1]
            else:
                g, a, h = yigin_al(D, secim[i:i + args.batch], T, artir=True)
                tahmin = model(g, a)
            kare = ((tahmin - h) ** 2) * agirlik                   # agirlikli kare hata (MSE)
            if args.donus_agirlik:                                 # donus agirligi: sadece direksiyon sutunu
                w = torch.ones_like(h)
                w[:, 0] = 1.0 + args.donus_agirlik * h[:, 0].abs()
                kare = kare * w
            kayip = kare.mean()
            if args.turev_agirlik:
                # TUREV KAYBI: penceredeki son k karede modelin direksiyon degisimi, uzmanin degisimine uysun.
                # Duz "yumusaklik" cezasi degil (o, donuslerde az cevirmeyi artirirdi): uzman hizla kiriyorsa model
                # de hizla kirmali; uzman sabitken model sicramamali.
                k = max(2, min(args.turev_kare, T))
                d_tahmin = tahmin_dizi[:, -k:, 0].diff(dim=1)
                d_hedef = h_dizi[:, -k:, 0].diff(dim=1)
                kayip = kayip + args.turev_agirlik * ((d_tahmin - d_hedef) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            kayip.backward()                                       # hatanin her parametreye "sorumluluk payi"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()                                             # parametreleri hatayi azaltacak yone biraz kaydir
            zamanlayici.step()
            toplam += kayip.item() * len(h)
        egitim_kaybi = toplam / len(secim)

        test = degerlendir(model, D, idx["val"], T)
        satir = {"tur": tur, "egitim_kaybi": egitim_kaybi, "taban_dir": taban["dir_derece"],
                 **{k: test[k] for k in ("dir_derece", "dir_donus_derece", "gaz_yuzde", "fren_yuzde")},
                 "puan": puan(test), "sure_sn": time.time() - t0}
        gunluk.append(satir)
        not_ = ""
        if satir["puan"] < en_iyi:
            en_iyi = satir["puan"]; son_test = test
            torch.save({"model": model.state_dict(), "tur": tur, "args": vars(args), "test": satir},
                       os.path.join(klasor, "en_iyi_model.pt"))
            not_ = "  <- en iyi, kaydedildi"
        print(f"  tur {tur:2d}/{args.tur} | egitim kaybi {egitim_kaybi:.4f} | TEST direksiyon {test['dir_derece']:5.2f} derece "
              f"(donuslerde {test['dir_donus_derece']:5.2f}) | gaz %{test['gaz_yuzde']:4.1f} | fren %{test['fren_yuzde']:4.1f} "
              f"| puan {satir['puan']:.3f} | {satir['sure_sn']:4.0f} sn{not_}", flush=True)

    with open(os.path.join(klasor, "gunluk.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(gunluk[0].keys()))
        w.writeheader(); w.writerows(gunluk)

    print("[4/4] Sonuclar")
    en_iyi_kayit = torch.load(os.path.join(klasor, "en_iyi_model.pt"), map_location=cihaz)
    model.load_state_dict(en_iyi_kayit["model"])
    grafikler(gunluk, son_test, klasor)
    print("  " + onnx_aktar(model, D, idx["val"], T, os.path.join(klasor, "model.onnx")))
    ms = hiz_olc(model, D, idx["val"], T)
    b = en_iyi_kayit["test"]
    print(f"  EN IYI TUR: {b['tur']} | direksiyon {b['dir_derece']:.2f} derece (taban {taban['dir_derece']:.2f}) | "
          f"donuslerde {b['dir_donus_derece']:.2f} (taban {taban['dir_donus_derece']:.2f}) | "
          f"gaz %{b['gaz_yuzde']:.1f} | fren %{b['fren_yuzde']:.1f} | secim: {args.secim}")
    print(f"  karar suresi: {ms:.1f} ms / ornek ({cihaz.type})")
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump({"en_iyi": b, "taban": taban, "parametre": rapor, "karar_suresi_ms": ms, "args": vars(args)},
                  f, indent=2, ensure_ascii=False)
    print(f"  Dosyalar: {klasor}")


if __name__ == "__main__":
    main()
