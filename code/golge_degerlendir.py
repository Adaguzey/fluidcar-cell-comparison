"""
FLUIDCAR - golge_degerlendir.py : GOLGE MOD DEGERLENDIRMESI (+ kopya testi)

Golge mod = insan (burada ogretmen) surer, model sadece "ben olsam ne yapardim" der, karsilastiririz.
Model araca dokunmaz. Bu script modeli test oturumunda tam olarak boyle calistirir ve 3 soruyu cevaplar:

  1) KOPYA TESTI: Model karar verirken neye bakiyor?
     Girdilerden birini "bilgisiz" hale getirip (her an ayni ortalama deger) hatanin ne kadar arttigina bakariz.
       - kamera gizlenince hata cok artiyorsa  -> model gercekten yola bakiyor (iyi)
       - gyro gizlenince hata cok artiyorsa    -> model direksiyonu aracin donusunden "kopya cekiyor" olabilir
  2) DURUMA GORE HATA: duz yol, viraj, yavaslama, duran arac, KALKIS anlari ayri ayri.
  3) KALKIS GECIKMESI: ogretmen duruptan kalktiginda model kac saniye sonra "gaz" diyor?

Calistirma (Spark'ta, venv acikken):
    python golge_degerlendir.py --model ~/fluidcar/sonuclar/20261008_085017/en_iyi_model.pt
    python golge_degerlendir.py --model ... --deneme          # hizli kontrol (orneklerin 1/8'i)

Ciktilar (modelin klasorunde golge_rapor/): rapor.json, rapor.txt, kopya_testi.png, kalkis_anlari.png
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SurucuModeli, model_kur                                                   # noqa: E402
from egit import (oturum_yukle, pencereler, yigin_al, arac_secimi, arac_sec,      # noqa: E402
                  MAKS_DIREKSIYON_DERECE, ARAC_SUTUNLARI, KOMUT_SUTUNLARI, arac_etiketi,
                  ortak_argumanlar, tekerlek_acisi)

PEDAL_ESIK = 0.10          # surus_testi.py'deki olu bolge ile ayni: bunun altindaki pedal "basilmamis" sayilir
KAYIT_HZ = 10              # 10 ornek = 1 saniye

# Kopya testi senaryolari: (ad, aciklama, gizlenecek girdi)
# Model o sinyali hic almiyorsa (or. --arac yok ile egitilmisse) senaryo atlanir.
SENARYOLAR = [
    ("normal",        "her sey acik (gercek golge mod)",              None),
    ("kamera_yok",    "kamera hep ayni ortalama goruntuyu gosteriyor", "kamera"),
    ("hiz_yok",       "hiz hep ayni ortalama deger",                   ["hiz"]),
    ("ivme_yok",      "ileri+yan ivme hep ayni ortalama deger",        ["ivme_x", "ivme_y"]),
    ("gyro_yok",      "donus hizi (gyro) hep ayni ortalama deger",     ["gyro"]),
    ("sadece_kamera", "hiz+ivme+gyro hepsi sabit, sadece kamera",      ["hiz", "ivme_x", "ivme_y", "gyro"]),
    # Yon komutu "bilinmiyor" (hepsi 0) = surucu sinyal vermedi. Ortalama ile DEGIL sifirla gizlenir,
    # cunku model egitimde "bilinmiyor"u boyle gordu.
    ("komut_yok",     "yon komutu hep 'bilinmiyor' (sinyal verilmedi)", "komut"),
]


def arg_parse():
    p = argparse.ArgumentParser(description="FLUIDCAR golge mod degerlendirmesi + kopya testi")
    p.add_argument("--model", required=True, help="en_iyi_model.pt yolu")
    p.add_argument("--veri", default=os.path.expanduser("~/fluidcar/data_v2"))
    p.add_argument("--oturum", nargs="*", default=None, help="hangi oturumlar (bos = split.json'daki test oturumu)")
    p.add_argument("--deneme", action="store_true", help="sadece ilk 60 saniyelik ornekler (kod calisiyor mu kontrolu)")
    p.add_argument("--etiket", default="", help="rapor klasorune ek ad (or. 'testv2' -> golge_rapor_testv2), baska test setleri icin")
    ortak_argumanlar(p)            # --isinma, --komut_ham (egit.py ile ayni veri kurallari)
    return p.parse_args()


def veri_yukle(args, T, secilen, ileri, cihaz):
    """Sadece degerlendirilecek oturumlari yukler. Model bu oturumlari egitimde HIC gormedi.
    Arac sinyalleri ve 'ileri' ayari modelin egitildigi ayarla AYNI hazirlanir."""
    adlar = args.oturum
    if not adlar:
        with open(os.path.join(args.veri, "split.json"), encoding="utf-8") as f:
            adlar = json.load(f)["val"]
    hepsi, idx, ofset = {"img": [], "arac": [], "hedef": [], "hiz": []}, [], 0
    for ad in adlar:
        print(f"  yukleniyor: {ad}", flush=True)
        otr = oturum_yukle(os.path.join(args.veri, ad), tut=not getattr(args, "komut_ham", False),
                           uzman_filtre=not getattr(args, "uzman_ham", False))
        otr["arac"] = arac_sec(otr["arac"], secilen)
        sonlar, _ = pencereler(otr, T, ofset, ileri, getattr(args, "isinma", None))
        idx.append(sonlar)
        for k in hepsi:
            hepsi[k].append(np.asarray(otr[k]))
        ofset += len(otr["arac"])
    D = {k: torch.from_numpy(np.concatenate(v)).to(cihaz) for k, v in hepsi.items()}
    D["ileri"] = ileri
    idx = np.concatenate(idx)
    if args.deneme:
        idx = idx[:600]
    return D, idx, adlar


def pedal_sinifi(gaz, fren):
    """Her an icin hangi pedala basiliyor: 0 = hicbiri, 1 = gaz, 2 = fren."""
    s = np.zeros(len(gaz), dtype=np.int8)
    s[(gaz >= PEDAL_ESIK) & (gaz > fren)] = 1
    s[(fren >= PEDAL_ESIK) & (fren >= gaz)] = 2
    return s


def durumlar(y, hiz):
    """Her ornegi bir surus durumuna ayirir (ogretmenin yaptigina ve hiza gore)."""
    kalkis = (hiz < 5) & (y[:, 1] >= PEDAL_ESIK) & (y[:, 1] > y[:, 2])     # dururken/cok yavasken gaza basiyor
    duran = (hiz < 1) & ~kalkis
    yavas = (hiz >= 1) & (y[:, 2] >= PEDAL_ESIK) & ~kalkis                  # hareket halinde fren
    viraj = (hiz >= 1) & (np.abs(y[:, 0]) > 0.10) & ~yavas & ~kalkis
    duz = (hiz >= 1) & ~viraj & ~yavas & ~kalkis
    return {"duz yol": duz, "viraj": viraj, "yavaslama (fren)": yavas, "duran arac": duran, "KALKIS": kalkis}


@torch.no_grad()
def tahmin_et(model, D, sonlar, T, gizle, ort_img, ort_arac, batch=128):
    """Modeli golge modda calistirir: ogretmenin surdugu kayda bakip her an kendi kararini soyler."""
    sonuc = []
    for i in range(0, len(sonlar), batch):
        g, a, _ = yigin_al(D, sonlar[i:i + batch], T)
        if gizle == "kamera":
            g = ort_img.expand_as(g)                    # yol bilgisi yok: hep ayni ortalama goruntu
        elif isinstance(gizle, tuple):                  # ("sifir", sutunlar): o girdiler hep 0 (komut 'bilinmiyor')
            a = a.clone()
            a[..., list(gizle[1])] = 0.0
        elif gizle:
            a = a.clone()
            a[..., gizle] = ort_arac[gizle]             # o girdi hep ayni sabit deger
        sonuc.append(model(g, a).float().cpu())
    return torch.cat(sonuc).numpy()


def olc(p, y, maske=None, hiz=None):
    """hiz (km/h) verilirse BIRINCIL olcu de hesaplanir: 'dir_tekerlek_derece' = iki on tekerlegin gercek ortalama
    acisinin RMSE'si (hiza gore kisma dahil, egit.tekerlek_acisi). 'dir_derece' = eski 'x70' olcusu (ikincil)."""
    if maske is not None:
        p, y = p[maske], y[maske]
        hiz = hiz[maske] if hiz is not None else None
    if len(y) == 0:
        return {"n": 0}
    rmse = np.sqrt(((p - y) ** 2).mean(axis=0))
    dogru = (pedal_sinifi(p[:, 1], p[:, 2]) == pedal_sinifi(y[:, 1], y[:, 2])).mean()
    r = {"n": int(len(y)), "dir_derece": float(rmse[0] * MAKS_DIREKSIYON_DERECE),
         "gaz_yuzde": float(rmse[1] * 100), "fren_yuzde": float(rmse[2] * 100), "pedal_dogru_yuzde": float(dogru * 100)}
    if hiz is not None:
        r["dir_tekerlek_derece"] = float(np.sqrt(((tekerlek_acisi(p[:, 0], hiz) - tekerlek_acisi(y[:, 0], hiz)) ** 2).mean()))
    return r


def kalkis_olaylari(y, hiz, sonlar):
    """Ogretmenin duruptan kalktigi anlari bulur: en az 1 sn gaza basmadan durmus, sonra gaza basmis."""
    ys = pedal_sinifi(y[:, 1], y[:, 2])
    olaylar = []
    for i in range(KAYIT_HZ, len(ys)):
        ardisik = sonlar[i] - sonlar[i - KAYIT_HZ] == KAYIT_HZ          # arada kesinti (valid=0) yok
        if ardisik and ys[i] == 1 and hiz[i - 1] < 1 and not (ys[i - KAYIT_HZ:i] == 1).any():
            olaylar.append(i)
    return olaylar


def kalkis_gecikmesi(p, sonlar, olaylar, limit_sn=5):
    """Her kalkis aninda model kac saniye sonra 'gaz' diyor? (limit icinde demediyse None = kacirdi)"""
    ps = pedal_sinifi(p[:, 1], p[:, 2])
    gecikmeler = []
    for i in olaylar:
        g = None
        for k in range(limit_sn * KAYIT_HZ):
            j = i + k
            if j >= len(ps) or sonlar[j] - sonlar[i] != k:
                break
            if ps[j] == 1:
                g = k / KAYIT_HZ
                break
        gecikmeler.append(g)
    yakalanan = [g for g in gecikmeler if g is not None]
    return {"olay_sayisi": len(olaylar),
            "medyan_gecikme_sn": float(np.median(yakalanan)) if yakalanan else None,
            "1sn_icinde_yuzde": 100 * sum(g <= 1.0 for g in yakalanan) / len(olaylar) if olaylar else None,
            f"{limit_sn}sn_icinde_hic_gaz_demedi": len(olaylar) - len(yakalanan),
            "gecikmeler_sn": gecikmeler}


def grafikler(sonuc, p_normal, y, hiz, olaylar, klasor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    adlar = [s[0] for s in SENARYOLAR if s[0] in sonuc]
    x = np.arange(len(adlar))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].bar(x - 0.2, [sonuc[a]["tum"]["dir_derece"] for a in adlar], 0.4, label="tum test")
    ax[0].bar(x + 0.2, [sonuc[a]["durum"]["viraj"].get("dir_derece", 0) for a in adlar], 0.4, label="sadece viraj")
    ax[0].axhline(2.0, color="green", ls=":", label="proje hedefi (2 derece)")
    ax[0].set_xticks(x, adlar, rotation=20); ax[0].set_ylabel("direksiyon hatasi (derece)")
    ax[0].set_title("Kopya testi: bir girdi gizlenince direksiyon hatasi"); ax[0].legend()
    ax[1].bar(x - 0.2, [sonuc[a]["tum"]["pedal_dogru_yuzde"] for a in adlar], 0.4, label="tum test")
    ax[1].bar(x + 0.2, [sonuc[a]["durum"]["KALKIS"].get("pedal_dogru_yuzde", 0) for a in adlar], 0.4, label="sadece KALKIS anlari")
    ax[1].set_xticks(x, adlar, rotation=20); ax[1].set_ylabel("dogru pedal (%)"); ax[1].set_ylim(0, 100)
    ax[1].set_title("Kopya testi: model dogru pedala basiyor mu?"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(klasor, "kopya_testi.png"), dpi=100); plt.close(fig)

    if not olaylar:
        return
    secilen = olaylar[:4]
    fig, ax = plt.subplots(len(secilen), 1, figsize=(12, 2.6 * len(secilen)), squeeze=False)
    for r, i in enumerate(secilen):
        a, b = max(0, i - 2 * KAYIT_HZ), min(len(y), i + 4 * KAYIT_HZ)
        t = (np.arange(a, b) - i) / KAYIT_HZ
        e = ax[r][0]
        e.plot(t, y[a:b, 1], "b-", lw=2, label="ogretmen gaz"); e.plot(t, p_normal[a:b, 1], color="orange", lw=2, label="model gaz")
        e.plot(t, y[a:b, 2], "b--", lw=1, label="ogretmen fren"); e.plot(t, p_normal[a:b, 2], "--", color="orange", lw=1, label="model fren")
        e.axvline(0, color="gray", ls=":"); e.set_ylabel(f"kalkis {r + 1}")
        e2 = e.twinx(); e2.plot(t, hiz[a:b], color="green", alpha=0.4); e2.set_ylabel("hiz km/s", color="green")
        if r == 0:
            e.legend(loc="upper left", fontsize=8)
    ax[-1][0].set_xlabel("saniye (0 = ogretmenin gaza bastigi an)")
    fig.suptitle("Kalkis anlari: ogretmen kalkarken model ne diyor?")
    fig.tight_layout(); fig.savefig(os.path.join(klasor, "kalkis_anlari.png"), dpi=100); plt.close(fig)


def main():
    args = arg_parse()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayit = torch.load(os.path.expanduser(args.model), map_location=cihaz)
    ea = kayit.get("args", {})                                   # modelin egitim ayarlari
    T, ileri = ea.get("pencere", 10), ea.get("ileri", 0)
    secilen = arac_secimi(ea.get("arac", ",".join(ARAC_SUTUNLARI)))
    model = model_kur(ea, max(1, len(secilen))).to(cihaz)
    model.load_state_dict(kayit["model"]); model.eval()
    klasor = os.path.join(os.path.dirname(os.path.expanduser(args.model)), "golge_rapor"
                          + (f"_{args.etiket}" if args.etiket else "") + ("_deneme" if args.deneme else ""))
    os.makedirs(klasor, exist_ok=True)
    print(f"[model] {args.model} (egitimdeki en iyi tur: {kayit.get('tur')}) | cihaz: {cihaz}")
    print(f"[ayar] arac sinyalleri: {', '.join(arac_etiketi(secilen)) or 'YOK'} | ileri: {ileri} kayit ({ileri / KAYIT_HZ:.1f} sn)"
          f" | isinma: ilk {args.isinma:g} sn atlanir | komut: {'ham' if args.komut_ham else 'kavsakta tutulur'}")

    print("[1/3] Test verisi yukleniyor")
    D, sonlar, adlar = veri_yukle(args, T, secilen, ileri, cihaz)
    hedef_idx = torch.as_tensor(sonlar + ileri, device=cihaz)    # cevabi istenen anlar
    y = D["hedef"][hedef_idx].cpu().numpy()
    hiz = D["hiz"][hedef_idx].cpu().numpy()
    maskeler = durumlar(y, hiz)
    olaylar = kalkis_olaylari(y, hiz, sonlar)
    print(f"  {len(sonlar)} ornek ({len(sonlar) / KAYIT_HZ / 60:.1f} dk surus) | {len(olaylar)} kalkis ani | "
          + ", ".join(f"{k}: {m.sum()}" for k, m in maskeler.items()))

    # "Bilgisiz" girdiler: tum test karelerinin ortalama goruntusu ve ortalama arac bilgisi
    toplam = torch.zeros(D["img"].shape[1:], device=cihaz)
    for i in range(0, len(D["img"]), 256):
        toplam += D["img"][i:i + 256].float().sum(0)
    ort_img = (toplam / len(D["img"])).permute(0, 3, 1, 2)[None, None] / 255.0     # (1, 1, 2, 3, H, W)
    ort_arac = D["arac"].mean(0)

    print("[2/3] Senaryolar calisiyor (her biri test oturumunun tamamini bastan sona golge modda izler)")
    sonuc, p_normal = {}, None
    for ad, aciklama, gizle in SENARYOLAR:
        if gizle == "komut":
            ki = tuple(secilen.index(s) for s in KOMUT_SUTUNLARI if s in secilen)
            if not ki:
                print(f"  {ad:<14} atlandi (model yon komutu almiyor)")
                continue
            gizle = ("sifir", ki)
        elif isinstance(gizle, list):                            # sinyal adlarini modelin girdi sirasina cevir
            gizle = [secilen.index(s) for s in gizle if s in secilen]
            if not gizle:
                print(f"  {ad:<14} atlandi (model bu sinyali zaten almiyor)")
                continue
        t0 = time.time()
        p = tahmin_et(model, D, sonlar, T, gizle, ort_img, ort_arac)
        if ad == "normal":
            p_normal = p
        sonuc[ad] = {"aciklama": aciklama, "tum": olc(p, y, hiz=hiz),
                     "durum": {k: olc(p, y, m, hiz=hiz) for k, m in maskeler.items()},
                     "kalkis": kalkis_gecikmesi(p, sonlar, olaylar)}
        print(f"  {ad:<14} bitti ({time.time() - t0:.0f} sn)", flush=True)

    print("[3/3] Rapor")
    satirlar = rapor_yaz(sonuc, adlar, len(sonlar))
    print("\n".join(satirlar))
    with open(os.path.join(klasor, "rapor.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    with open(os.path.join(klasor, "rapor.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "arac": secilen, "ileri": ileri, "oturumlar": adlar,
                   "isinma_sn": args.isinma, "komut_ham": args.komut_ham,
                   "ornek_sayisi": int(len(sonlar)), "sonuc": sonuc}, f, indent=2, ensure_ascii=False)
    grafikler(sonuc, p_normal, y, hiz, olaylar, klasor)
    print(f"\n  Dosyalar: {klasor}")


def rapor_yaz(sonuc, adlar, n):
    f = lambda v, fmt="{:6.2f}": "   -  " if v is None else fmt.format(v)
    s = [f"GOLGE MOD DEGERLENDIRMESI | test oturumu: {', '.join(adlar)} | {n} ornek", ""]
    t = sonuc["normal"]["tum"]
    s.append(f"0) BIRINCIL OLCU: direksiyon RMSE = {t['dir_tekerlek_derece']:.2f} derece (iki on tekerlegin gercek ortalama acisi,"
             f" hiza gore kisma dahil) | ikincil 'x70' olcusu: {t['dir_derece']:.2f} derece")
    s.append("   (asagidaki tablolarda 'tek(der)' = birincil olcu, 'dir(der)' = x70 olcusu)")
    s.append("")
    s.append("1) KOPYA TESTI: bir girdi gizlenince ne oluyor?  (x = normale gore kac kat hata, x70 olcusuyle)")
    s.append(f"   {'senaryo':<14} {'tek(der)':>9} {'dir(der)':>9} {'viraj(der)':>11} {'gaz%':>6} {'fren%':>6} {'pedal dogru%':>13} {'kalkis gecikme(sn)':>19}")
    n0 = sonuc["normal"]["tum"]["dir_derece"]
    for ad, _, _ in SENARYOLAR:
        if ad not in sonuc:
            continue
        r, k = sonuc[ad], sonuc[ad]["kalkis"]
        s.append(f"   {ad:<14} {r['tum']['dir_tekerlek_derece']:9.2f} {r['tum']['dir_derece']:6.2f} x{r['tum']['dir_derece'] / n0:<3.1f}"
                 f"{f(r['durum']['viraj'].get('dir_derece')):>9}  {r['tum']['gaz_yuzde']:6.1f} {r['tum']['fren_yuzde']:6.1f}"
                 f" {r['tum']['pedal_dogru_yuzde']:10.1f}    {f(k['medyan_gecikme_sn']):>12}")
    s += ["", "2) DURUMA GORE HATA (normal golge mod)"]
    s.append(f"   {'durum':<18} {'ornek':>6} {'tek(der)':>9} {'dir(der)':>9} {'gaz%':>6} {'fren%':>6} {'pedal dogru%':>13}")
    for d, r in sonuc["normal"]["durum"].items():
        if r["n"] == 0:
            s.append(f"   {d:<18} {0:>6}   (bu durumda ornek yok)"); continue
        s.append(f"   {d:<18} {r['n']:>6} {r['dir_tekerlek_derece']:9.2f} {r['dir_derece']:9.2f} {r['gaz_yuzde']:6.1f} {r['fren_yuzde']:6.1f} {r['pedal_dogru_yuzde']:13.1f}")
    k = sonuc["normal"]["kalkis"]
    s += ["", "3) KALKIS ANLARI (normal golge mod)",
          f"   ogretmen {k['olay_sayisi']} kez duruptan kalkti. Model 'gaz' demeyi medyan {f(k['medyan_gecikme_sn'], '{:.1f}')} sn geciktirdi;",
          f"   kalkislarin %{f(k['1sn_icinde_yuzde'], '{:.0f}')}'inde 1 sn icinde gaz dedi, {k['5sn_icinde_hic_gaz_demedi']} kalkista 5 sn boyunca hic gaz demedi."]
    return s


if __name__ == "__main__":
    main()
