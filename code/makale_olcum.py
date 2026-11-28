"""
FLUIDCAR - makale_olcum.py (20 Kasim 2026): MAKALE OLCUMLERI — RQ3 (kare kaybi), RQ4 (dagilim kaymasi), RQ5 (belirsizlik)

Egitim yapmaz. Bir modeli gelistirme setinde golge modda calistirir ve su kosullarda olcer:
  normal        : her sey acik
  kare_%10/30/50: pencerenin son karesi haric, kareler rastgele atilir (eksik gozlem). CfC gercek dt alir,
                  LSTM/GRU'ya dt-1 ek girdi gider (model.py). 3 rastgele maske, ortalamasi raporlanir.
  gurultu_%5/10 : test karelerine piksel gurultusu (egitim artirimi %2 idi)
  gece / yagmur : oturum adindaki hava etiketine gore alt kumeler (normal tahminlerden)
  bulanik       : --bulanik_veri verilirse ayni oturumlarin EgoBlur kopyasi
MC-Dropout (RQ5): birlestirme sonrasi dropout acik, --mc gecis (varsayilan 20). Belirsizlik = gecislerin tekerlek
  acisi standart sapmasi. Raporlanan: belirsizlik-|hata| Spearman korelasyonu, en belirsiz %10/%20 atilinca RMSE
  (secici tahmin), her kosulda ortalama belirsizlik. Dropout'u 0 olan modelde MC anlamsizdir (uyarilir).

HIZ: goz (CNN) her kareyi BIR KEZ isler ve ozellikleri saklar; kare silme ve MC gecisleri yalnizca birlestirme +
  hucre + karar katmanlarini calistirir (goz dropout'tan ve dt'den bagimsizdir). Model basina birkac dakika.

Calistirma (Spark, ~/fluidcar icinde):
  python makale_olcum.py --model sonuclar/<klasor>/en_iyi_model.pt --veri data_gelistirme_v7 --etiket h_cfc64_t0
  python makale_olcum.py --liste sonuclar/makale_hucre_modelleri.txt --veri data_gelistirme_v7 [--bulanik_veri data_gelistirme_v7_bulanik]
  --deneme: ilk 600 ornek, 3 MC gecisi (kod kontrolu)
27 Kasim 2026: 'kamera_gizli' kosulu eklendi (H-A4 viraj orani). Cikti: sonuclar/makale_olcum/<etiket>.json (ozet) ve <etiket>.npz (ornek bazli hata/belirsizlik; sekiller icin)
"""
import argparse, json, os, sys, time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import model_kur                                                                 # noqa: E402
from egit import arac_secimi, arac_etiketi, ARAC_SUTUNLARI, ISINMA_SN, tekerlek_acisi       # noqa: E402
from golge_degerlendir import veri_yukle, durumlar                                          # noqa: E402

KARE_ORANLARI = (0.10, 0.30, 0.50)
GURULTULER = (0.05, 0.10)
MASKE_TOHUMLARI = (0, 1, 2)


def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[], help="en_iyi_model.pt (birden cok verilebilir)")
    p.add_argument("--liste", default=None, help="makale_hucre_modelleri.txt: satir = '<etiket> tohum<N> <klasor>/ ...'")
    p.add_argument("--etiket", default=None, help="tek --model icin cikti adi (liste verilince satirdan uretilir)")
    p.add_argument("--veri", required=True)
    p.add_argument("--bulanik_veri", default=None, help="ayni oturumlarin bulanik kopyasi (ornegin data_gelistirme_v7_bulanik)")
    p.add_argument("--cikti", default=os.path.expanduser("~/fluidcar/sonuclar/makale_olcum"))
    p.add_argument("--mc", type=int, default=20, help="MC-Dropout gecis sayisi")
    p.add_argument("--deneme", action="store_true")
    return p.parse_args()


# ------------------------------------------------------------------ yardimcilar
def rmse(e2, m=None):
    e2 = e2 if m is None else e2[m]
    return float(np.sqrt(e2.mean())) if len(e2) else float("nan")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64); rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def hava_sinifi(ad):
    u = ad.lower()
    return {"gece": "night" in u, "yagmur": ("wet" in u) or ("rain" in u), "sis": "fog" in u}


@torch.no_grad()
def kodla(model, img, batch=512, gurultu=0.0, tohum=0):
    """Tum kayitlarin iki kameralik ozelliklerini bir kez cikarir: (N, 2*goz_boyut). gurultu > 0 ise piksel gurultusu eklenir."""
    g = torch.Generator(device=img.device); g.manual_seed(1000 + tohum)
    N = img.shape[0]; cik = []
    for i in range(0, N, batch):
        x = img[i:i + batch].permute(0, 1, 4, 2, 3).float() / 255.0            # (b, 2, 3, H, W)
        if gurultu > 0:
            x = (x + gurultu * torch.randn(x.shape, generator=g, device=x.device)).clamp(0, 1)
        b = x.shape[0]
        f = model.goz(x.reshape(b * 2, *x.shape[2:]))                           # (b*2, goz_boyut)
        cik.append(f.reshape(b, -1))
    return torch.cat(cik)


def mc_ac(model, ac):
    """Yalnizca Dropout katmanlarini egitim moduna alir (MC-Dropout); gerisi eval kalir."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(ac)


@torch.no_grad()
def tahmin(model, F, arac, sonlar, ofsetler, dt_birim, batch=1024):
    """F: (N, 2g) kare ozellikleri. Her ornek icin pencere = sonlar + ofsetler (k kare; ofsetler negatif, sonuncusu 0).
    dt_birim: (k,) adim biriminde kareler arasi sure (ilk adim 1). Donus: (n, 3) tahmin."""
    of = torch.as_tensor(ofsetler, device=F.device)
    dt = torch.as_tensor(dt_birim, device=F.device, dtype=F.dtype)
    cik = []
    for i in range(0, len(sonlar), batch):
        s = torch.as_tensor(sonlar[i:i + batch], device=F.device)
        kare = s[:, None] + of[None, :]                                          # (b, k)
        x = model.birlestir(torch.cat([F[kare], arac[kare]], dim=-1))            # (b, k, birlesik)
        h = model._hucre(x, dt[None, :].expand(len(s), -1))                       # (b, k, birim)
        cik.append(model._cikis(model.karar(h[:, -1])).float().cpu())
    return torch.cat(cik).numpy()


def mc_tahmin(model, F, arac, sonlar, ofsetler, dt, hiz, gecis):
    """MC-Dropout: 'gecis' kez tahmin; ortalama tahmin ve tekerlek acisi standart sapmasi (belirsizlik) doner."""
    mc_ac(model, True)
    torch.manual_seed(0)
    P = np.stack([tahmin(model, F, arac, sonlar, ofsetler, dt) for _ in range(gecis)])   # (G, n, 3)
    mc_ac(model, False)
    aci = np.stack([tekerlek_acisi(P[g, :, 0], hiz) for g in range(gecis)])             # (G, n) derece
    return P.mean(0), aci.std(0)


def hata_tek(p, y, hiz):
    return (tekerlek_acisi(p[:, 0], hiz) - tekerlek_acisi(y[:, 0], hiz)) ** 2


def kare_maskeleri(T, oran, n, tohum):
    """Her ornek icin pencerenin ilk T-1 karesinden rastgele 'oran' kadarini atar; son kare hep kalir.
    Ayni tutma deseni olan ornekler gruplanir (toplu calistirma icin). Donus: {desen(tuple): ornek_indisleri}"""
    rng = np.random.default_rng(100 * tohum + int(oran * 100))
    tut = rng.random((n, T - 1)) >= oran                                         # True = kare kaldi
    tut = np.concatenate([tut, np.ones((n, 1), dtype=bool)], axis=1)             # son kare hep var
    gruplar = {}
    for i, satir in enumerate(map(tuple, tut)):
        gruplar.setdefault(satir, []).append(i)
    return gruplar


def desen_to_ofset_dt(desen, T):
    kalan = [j for j, k in enumerate(desen) if k]                                # kalan karelerin pencere icindeki yeri
    ofsetler = [j - (T - 1) for j in kalan]                                      # son kare = 0
    dt = [1.0] + [float(kalan[j] - kalan[j - 1]) for j in range(1, len(kalan))]  # adim biriminde (1 = 0,1 sn)
    return ofsetler, dt


# ------------------------------------------------------------------ bir model
def model_olc(yol, etiket, args, cihaz, onbellek):
    t0 = time.time()
    kayit = torch.load(os.path.expanduser(yol), map_location=cihaz, weights_only=False)
    ea = kayit.get("args", {})
    T, ileri = int(ea.get("pencere", 10)), int(ea.get("ileri", 0))
    secilen = arac_secimi(ea.get("arac", ",".join(ARAC_SUTUNLARI)))
    model = model_kur(ea, max(1, len(secilen))).to(cihaz)
    model.load_state_dict(kayit["model"]); model.eval()
    dropout = float(ea.get("dropout", 0.0) or 0.0)
    hucre = getattr(model, "hucre_tipi", "cfc")
    print(f"\n=== {etiket} | {hucre} | birim {ea.get('cfc_birim', 64)} | dropout {dropout} | {os.path.basename(os.path.dirname(yol))}", flush=True)
    if dropout == 0:
        print("  uyari: dropout 0 -> MC-Dropout belirsizligi anlamsiz (hep 0 olacak)", flush=True)

    # veri (ayni arac secimi/pencere icin onbellekten)
    anahtar = (tuple(secilen), T, ileri)
    if anahtar not in onbellek:
        ns = SimpleNamespace(veri=args.veri, oturum=None, deneme=args.deneme, isinma=ISINMA_SN, komut_ham=False)
        D, sonlar, adlar = veri_yukle(ns, T, secilen, ileri, cihaz)
        # oturum numarasi: her kaydin hangi oturuma ait oldugu (veri_yukle sirasiyla birlestirir)
        import csv
        uz = []
        for ad in adlar:
            with open(os.path.join(args.veri, ad, "log.csv"), newline="") as f:
                uz.append(sum(1 for _ in csv.DictReader(f)))
        oturum = np.searchsorted(np.cumsum(uz), sonlar + ileri, side="right")
        Db = None
        if args.bulanik_veri:
            nsb = SimpleNamespace(veri=args.bulanik_veri, oturum=adlar, deneme=args.deneme, isinma=ISINMA_SN, komut_ham=False)
            Db, sonlar_b, _ = veri_yukle(nsb, T, secilen, ileri, cihaz)
            if not np.array_equal(sonlar_b, sonlar):
                print("  uyari: bulanik set farkli pencereler uretti, bulanik olcum atlaniyor", flush=True); Db = None
        onbellek[anahtar] = (D, sonlar, adlar, oturum, Db)
    D, sonlar, adlar, oturum, Db = onbellek[anahtar]
    hi = sonlar + ileri
    y = D["hedef"][torch.as_tensor(hi, device=cihaz)].cpu().numpy()
    hiz = D["hiz"][torch.as_tensor(hi, device=cihaz)].cpu().numpy()
    arac = D["arac"]
    dur = durumlar(y, hiz); viraj = dur["viraj"]; hareket = hiz >= 1
    hava = {k: np.zeros(len(sonlar), dtype=bool) for k in ("gece", "yagmur", "sis")}
    for s, ad in enumerate(adlar):
        for k, v in hava_sinifi(ad).items():
            hava[k] |= (oturum == s) & v

    # goz ozellikleri (bir kez)
    F = kodla(model, D["img"])
    tam_of = list(range(-(T - 1), 1)); tam_dt = [1.0] * T
    G = args.mc if not args.deneme else 3
    R = {"etiket": etiket, "model": yol, "hucre": hucre, "birim": int(ea.get("cfc_birim", 64)), "dropout": dropout,
         "veri": args.veri, "ornek": int(len(sonlar)), "mc_gecis": G, "kosullar": {}}
    npz = {"hiz": hiz, "oturum": oturum, "viraj": viraj, "gece": hava["gece"], "yagmur": hava["yagmur"]}

    def kosul_kaydet(ad, p, unc=None, ek=None):
        e2 = hata_tek(p, y, hiz)
        r = {"tek": rmse(e2), "tek_hareketli": rmse(e2, hareket), "tek_viraj": rmse(e2, viraj),
             "gaz_yuzde": 100 * rmse((p[:, 1] - y[:, 1]) ** 2), "fren_yuzde": 100 * rmse((p[:, 2] - y[:, 2]) ** 2)}
        if unc is not None:
            e = np.sqrt(e2)
            sira = np.argsort(unc)                                           # kucukten buyuge belirsizlik
            r.update({"belirsizlik_ort": float(unc.mean()), "spearman_belirsizlik_hata": spearman(unc, e),
                      "tek_en_emin_%90": rmse(e2[sira[:int(0.9 * len(sira))]]),
                      "tek_en_emin_%80": rmse(e2[sira[:int(0.8 * len(sira))]]),
                      "belirsizlik_viraj": float(unc[viraj].mean()) if viraj.any() else float("nan"),
                      "belirsizlik_duran": float(unc[~hareket].mean()) if (~hareket).any() else float("nan")})
            npz[f"unc_{ad}"] = unc.astype(np.float32)
        if ek: r.update(ek)
        npz[f"hata_{ad}"] = np.sqrt(e2).astype(np.float32)
        R["kosullar"][ad] = r
        print(f"  {ad:<14} tek {r['tek']:.2f} | hareketli {r['tek_hareketli']:.2f} | viraj {r['tek_viraj']:.2f}"
              + (f" | belirsizlik {r['belirsizlik_ort']:.2f} der, rho {r['spearman_belirsizlik_hata']:+.2f}, "
                 f"en emin %90 -> {r['tek_en_emin_%90']:.2f}" if unc is not None else ""), flush=True)

    # 1) normal (deterministik) + MC
    p = tahmin(model, F, arac, sonlar, tam_of, tam_dt)
    p_mc, unc = mc_tahmin(model, F, arac, sonlar, tam_of, tam_dt, hiz, G)
    kosul_kaydet("normal", p)
    kosul_kaydet("normal_mc", p_mc, unc)
    # hava alt kumeleri (normal tahminden)
    e2 = hata_tek(p, y, hiz)
    R["hava"] = {k: {"ornek": int(m.sum()), "tek": rmse(e2, m), "tek_hareketli": rmse(e2, m & hareket),
                     "belirsizlik_ort": float(unc[m].mean()) if m.any() else float("nan")} for k, m in hava.items()}
    R["hava"]["gunduz_kuru"] = {"ornek": int((~hava["gece"] & ~hava["yagmur"]).sum()),
                                "tek": rmse(e2, ~hava["gece"] & ~hava["yagmur"]),
                                "belirsizlik_ort": float(unc[~hava["gece"] & ~hava["yagmur"]].mean())}
    print("  hava: " + " | ".join(f"{k} {v['tek']:.2f} (n={v['ornek']}, unc {v['belirsizlik_ort']:.2f})" for k, v in R["hava"].items()), flush=True)
    R["oturum"] = {adlar[s]: {"tek": rmse(e2, oturum == s), "belirsizlik_ort": float(unc[oturum == s].mean())} for s in range(len(adlar))}

    # 2) kare kaybi
    for oran in KARE_ORANLARI:
        tekler, teklers_viraj = [], []
        unc_ort = None
        for mt in MASKE_TOHUMLARI:
            gruplar = kare_maskeleri(T, oran, len(sonlar), mt)
            P = np.zeros_like(p); U = np.zeros(len(sonlar))
            for desen, idx in gruplar.items():
                idx = np.asarray(idx); of, dt = desen_to_ofset_dt(desen, T)
                if mt == 0 and dropout > 0:
                    P[idx], U[idx] = mc_tahmin(model, F, arac, sonlar[idx], of, dt, hiz[idx], G)
                else:
                    P[idx] = tahmin(model, F, arac, sonlar[idx], of, dt)
            e2k = hata_tek(P, y, hiz); tekler.append(rmse(e2k)); teklers_viraj.append(rmse(e2k, viraj))
            if mt == 0:
                ad = f"kare_%{int(oran * 100)}"
                kosul_kaydet(ad, P, U if dropout > 0 else None, {"maske_tohumu": mt})
        R["kosullar"][f"kare_%{int(oran * 100)}"].update({"tek_3maske_ort": float(np.mean(tekler)), "tek_3maske": tekler,
                                                           "tek_viraj_3maske_ort": float(np.mean(teklers_viraj))})
        print(f"    kare_%{int(oran * 100)}: 3 maske ort {np.mean(tekler):.2f} ({', '.join(f'{t:.2f}' for t in tekler)})", flush=True)

    # 3) gurultu
    for g in GURULTULER:
        Fg = kodla(model, D["img"], gurultu=g)
        pg = tahmin(model, Fg, arac, sonlar, tam_of, tam_dt)
        if dropout > 0:
            pm, ug = mc_tahmin(model, Fg, arac, sonlar, tam_of, tam_dt, hiz, G)
            kosul_kaydet(f"gurultu_%{int(g * 100)}", pg, ug)
        else:
            kosul_kaydet(f"gurultu_%{int(g * 100)}", pg)
        del Fg

    # 4) bulanik
    if Db is not None:
        Fb = kodla(model, Db["img"])
        pb = tahmin(model, Fb, Db["arac"], sonlar, tam_of, tam_dt)
        if dropout > 0:
            pm, ub = mc_tahmin(model, Fb, Db["arac"], sonlar, tam_of, tam_dt, hiz, G)
            kosul_kaydet("bulanik", pb, ub)
        else:
            kosul_kaydet("bulanik", pb)
        del Fb

    # 5) kamera gizli (H-A4; WP3 son_olcum.py H3 ile ayni tanim): her karenin yerine tum karelerin ortalama goruntusu
    #    konur -> yol bilgisi yok. Olcu: viraj RMSE (kamera gizli) / viraj RMSE (normal). Esik 1.5.
    toplam = torch.zeros(D["img"].shape[1:], device=cihaz, dtype=torch.float32)
    for i in range(0, len(D["img"]), 256):
        toplam += D["img"][i:i + 256].float().sum(0)
    ort = (toplam / len(D["img"]))[None]                                       # (1, 2, H, W, 3), 0-255 float
    Fk = kodla(model, ort).expand(F.shape[0], -1)                              # her kare icin ayni "bilgisiz" ozellik
    pk = tahmin(model, Fk, arac, sonlar, tam_of, tam_dt)
    oran = rmse(hata_tek(pk, y, hiz), viraj) / R["kosullar"]["normal"]["tek_viraj"]
    kosul_kaydet("kamera_gizli", pk, None, {"viraj_oran": float(oran)})
    print(f"    kamera gizli / normal viraj orani: {oran:.2f} (esik 1.5)", flush=True)
    del Fk, ort, toplam

    R["sure_sn"] = round(time.time() - t0, 1)
    os.makedirs(args.cikti, exist_ok=True)
    with open(os.path.join(args.cikti, f"{etiket}.json"), "w", encoding="utf-8") as fp:
        json.dump(R, fp, indent=2, ensure_ascii=False)
    np.savez_compressed(os.path.join(args.cikti, f"{etiket}.npz"), **npz)
    print(f"  kaydedildi: {args.cikti}/{etiket}.json  ({R['sure_sn']} sn)", flush=True)
    del F; torch.cuda.empty_cache()
    return R


def main():
    args = arg_parse()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isler = []
    for i, m in enumerate(args.model):
        isler.append((m, args.etiket if (args.etiket and len(args.model) == 1) else f"model{i}"))
    if args.liste:
        with open(args.liste, encoding="utf-8") as f:
            for satir in f:
                par = satir.split()
                if len(par) >= 3:
                    isler.append((os.path.join(par[2], "en_iyi_model.pt"), f"{par[0]}_{par[1]}"))
    if not isler:
        sys.exit("--model ya da --liste verin")
    print(f"[makale olcum] {len(isler)} model | veri {args.veri} | MC {args.mc}" + (" | DENEME" if args.deneme else ""), flush=True)
    onbellek, ozet = {}, []
    for yol, et in isler:
        try:
            R = model_olc(yol, et, args, cihaz, onbellek)
            k = R["kosullar"]
            ozet.append((et, R["hucre"], R["birim"], k["normal"]["tek"], k["kare_%30"]["tek_3maske_ort"], k["kare_%50"]["tek_3maske_ort"],
                         k["gurultu_%10"]["tek"], R["hava"]["gece"]["tek"],
                         k["normal_mc"].get("spearman_belirsizlik_hata", float("nan")), k["normal_mc"].get("tek_en_emin_%90", float("nan"))))
        except Exception as e:                                                   # bir model patlarsa digerleri devam etsin
            print(f"!!! {et} hata: {type(e).__name__}: {e}", flush=True)
    print("\n===== OZET (tekerlek acisi RMSE, derece) =====")
    print(f"{'etiket':<18} {'hucre':<5} {'birim':>5} {'normal':>7} {'kare30':>7} {'kare50':>7} {'gur10':>7} {'gece':>7} {'rho':>6} {'emin90':>7}")
    for o in ozet:
        print(f"{o[0]:<18} {o[1]:<5} {o[2]:>5} {o[3]:>7.2f} {o[4]:>7.2f} {o[5]:>7.2f} {o[6]:>7.2f} {o[7]:>7.2f} {o[8]:>+6.2f} {o[9]:>7.2f}")
    with open(os.path.join(args.cikti, "ozet.txt"), "a", encoding="utf-8") as fp:
        for o in ozet:
            fp.write("\t".join(str(x) for x in o) + "\n")


if __name__ == "__main__":
    main()
