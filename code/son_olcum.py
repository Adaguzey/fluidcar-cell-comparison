"""
FLUIDCAR - son_olcum.py (4 Kasim 2026): Milestone 2 SON OLCUMU, on kayittaki kurallarla (OSF).

Her model test setinde BIR KEZ calistirilir. Hesaplananlar (on kayit b.5-6):
  H1  komutlu modellerin (2 tohum) ortalama direksiyon RMSE'si <= 2,0 derece   (birincil olcu: gercek ortalama tekerlek acisi)
  H2  komutlu ortalama - komutsuz ortalama < 0 ve oturum bazli %95 GA 0'i icermiyor
  H3  kamera gizlenince virajdaki RMSE / normal virajdaki RMSE >= 1,5 (her iki komutlu tohum)
  Ek  x70 (ikincil) olcu, hareketli ornekler, oturum bazinda, gunduz/gece, pedallar
Belirsizlik: 6 oturum uzerinden oturum bazli bootstrap (10.000 tekrar, tohum 0).

Calistirma (Spark, FLUIDCAR ortami):
  python son_olcum.py --veri data_test_v6 --komutlu K0 K1 --komutsuz N0 N1 --etiket normal --osf <kayit linki>
"""
import argparse, csv, json, os, sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SurucuModeli, model_kur                                                    # noqa: E402
from egit import (arac_secimi, arac_etiketi, ARAC_SUTUNLARI, MAKS_DIREKSIYON_DERECE, ISINMA_SN,   # noqa: E402
                  tekerlek_acisi)
from golge_degerlendir import veri_yukle, tahmin_et, durumlar, pedal_sinifi       # noqa: E402

HEDEF_H1 = 2.0
ESIK_H3 = 1.5


def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", required=True)
    p.add_argument("--komutlu", nargs=2, required=True, help="komutlu modeller: tohum 0 ve tohum 1 (en_iyi_model.pt)")
    p.add_argument("--komutsuz", nargs=2, required=True, help="komutsuz modeller: tohum 0 ve tohum 1")
    p.add_argument("--etiket", required=True, help="normal / bulanik")
    p.add_argument("--osf", default="", help="OSF kayit linki (on kayit yuklenmeden son olcum yapilmaz)")
    p.add_argument("--gelistirme", action="store_true",
                   help="ACIK gelistirme setinde ayni hesaplar (OSF gerekmez); kilitli test setinde (data_test_v6*) KULLANILAMAZ")
    p.add_argument("--cikti", default=os.path.expanduser("~/fluidcar/sonuclar/son_olcum"))
    p.add_argument("--tekrar", type=int, default=10000)
    p.add_argument("--deneme", action="store_true", help="kod kontrolu: ilk 600 ornek, 200 bootstrap")
    p.add_argument("--topluluk", action="store_true",
                   help="(14 Kasim) TOHUM TOPLULUGU: iki tohumun ciktilari ORTALANIR ve tek bir model gibi olculur. "
                        "H1 bu topluluk modelinin degeri olur (iki ayni degerin ortalamasi); komutsuz taraf da ayni "
                        "sekilde toplulastirilir, boylece H2 esit sartlarda kalir.")
    return p.parse_args()


def model_calistir(yol, args, cihaz):
    """Bir modeli test setinde calistirir; her ornek icin hata kareleri ve oturum numarasi doner."""
    kayit = torch.load(os.path.expanduser(yol), map_location=cihaz)
    ea = kayit.get("args", {})
    T, ileri = ea.get("pencere", 10), ea.get("ileri", 0)
    secilen = arac_secimi(ea.get("arac", ",".join(ARAC_SUTUNLARI)))
    model = model_kur(ea, max(1, len(secilen))).to(cihaz)
    model.load_state_dict(kayit["model"]); model.eval()
    ns = SimpleNamespace(veri=args.veri, oturum=None, deneme=args.deneme, isinma=ISINMA_SN, komut_ham=False)
    D, sonlar, adlar = veri_yukle(ns, T, secilen, ileri, cihaz)
    uzunluk = []
    for ad in adlar:
        with open(os.path.join(args.veri, ad, "log.csv"), newline="") as f:
            uzunluk.append(sum(1 for _ in csv.DictReader(f)))
    h = sonlar + ileri
    oturum = np.searchsorted(np.cumsum(uzunluk), h, side="right")       # her ornegin oturum numarasi
    hi = torch.as_tensor(h, device=cihaz)
    y = D["hedef"][hi].cpu().numpy(); hiz = D["hiz"][hi].cpu().numpy()
    toplam = torch.zeros(D["img"].shape[1:], device=cihaz)
    for i in range(0, len(D["img"]), 256):
        toplam += D["img"][i:i + 256].float().sum(0)
    ort_img = (toplam / len(D["img"])).permute(0, 3, 1, 2)[None, None] / 255.0
    p = tahmin_et(model, D, sonlar, T, None, ort_img, D["arac"].mean(0))
    p_kam = tahmin_et(model, D, sonlar, T, "kamera", ort_img, D["arac"].mean(0))
    del D; torch.cuda.empty_cache()
    return {"ad": os.path.basename(os.path.dirname(os.path.expanduser(yol))), "arac": arac_etiketi(secilen),
            "oturumlar": adlar, "oturum": oturum, "hiz": hiz, "y": y, "p": p, "p_kam": p_kam,
            **hata_alanlari(p, p_kam, y, hiz)}


def hata_alanlari(p, p_kam, y, hiz):
    """Ham tahminlerden (steer, gaz, fren) hata karelerini uretir. Hem tek model hem topluluk icin ayni."""
    tek = lambda q: (tekerlek_acisi(q[:, 0], hiz) - tekerlek_acisi(y[:, 0], hiz)) ** 2
    return {"viraj": durumlar(y, hiz)["viraj"],
            "e_tek": tek(p), "e_tek_kam": tek(p_kam), "e_x70": ((p[:, 0] - y[:, 0]) * MAKS_DIREKSIYON_DERECE) ** 2,
            "e_gaz": (p[:, 1] - y[:, 1]) ** 2, "e_fren": (p[:, 2] - y[:, 2]) ** 2,
            "pedal_dogru": pedal_sinifi(p[:, 1], p[:, 2]) == pedal_sinifi(y[:, 1], y[:, 2])}


def topluluk_yap(r0, r1):
    """Iki tohumun ciktilarini ortalar (direksiyon komutu, gaz, fren); hatalar bu ortalamadan yeniden hesaplanir.
    Kamera gizli tahminler de ayni sekilde ortalanir, boylece H3 topluluk icin de olculebilir."""
    p = (r0["p"] + r1["p"]) / 2
    p_kam = (r0["p_kam"] + r1["p_kam"]) / 2
    ad = f"TOPLULUK({r0['ad'][:22]}+{r1['ad'][:22]})"
    return {**r0, "ad": ad, "p": p, "p_kam": p_kam, **hata_alanlari(p, p_kam, r0["y"], r0["hiz"])}


def rmse(e, m=None):
    e = e if m is None else e[m]
    return float(np.sqrt(e.mean())) if len(e) else float("nan")


def oturum_toplam(r, anahtar, S, m=None):
    """Her oturum icin (hata karesi toplami, ornek sayisi) -> bootstrap'ta agirliklandirilir."""
    e = r[anahtar] if m is None else np.where(m, r[anahtar], 0.0)
    n = np.ones(len(e)) if m is None else m.astype(float)
    return np.bincount(r["oturum"], e, S), np.bincount(r["oturum"], n, S)


def main():
    args = arg_parse()
    if args.gelistirme:
        if "data_test_v6" in os.path.basename(os.path.normpath(args.veri)):
            sys.exit("--gelistirme kilitli test setinde (data_test_v6*) kullanilamaz.")
        args.osf = "GELISTIRME (kilitli test degil, OSF gerekmez)"
    elif not args.osf.startswith("http") or "osf.io" not in args.osf:
        sys.exit("--osf gecerli bir OSF kayit linki olmali (on kayit yuklenmeden son olcum yapilmaz).")
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 200 if args.deneme else args.tekrar
    print(f"[son olcum] {args.veri} | etiket {args.etiket} | OSF {args.osf} | bootstrap {B}", flush=True)
    rol = [("K0", args.komutlu[0]), ("K1", args.komutlu[1]), ("N0", args.komutsuz[0]), ("N1", args.komutsuz[1])]
    R = {}
    for kod, yol in rol:
        print(f"  calisiyor: {kod} {yol}", flush=True)
        R[kod] = model_calistir(yol, args, cihaz)
    S = len(R["K0"]["oturumlar"])
    assert all(R[k]["oturumlar"] == R["K0"]["oturumlar"] and np.array_equal(R[k]["oturum"], R["K0"]["oturum"]) for k in R)
    if args.topluluk:
        # Iki tohum tek bir model gibi calisir: ciktilar ortalanir. K0 ve K1 ayni toplulugu gosterir, boylece
        # "2 tohumun ortalamasi" olan H1 dogrudan toplulugun degeri olur; komutsuz taraf da ayni sekilde.
        KE = topluluk_yap(R["K0"], R["K1"]); NE = topluluk_yap(R["N0"], R["N1"])
        print(f"  topluluk: {KE['ad']}  ve  {NE['ad']}", flush=True)
        R["K0"] = R["K1"] = KE; R["N0"] = R["N1"] = NE

    # --- nokta tahminleri
    nokta = {}
    for k, r in R.items():
        hareket = r["hiz"] >= 1
        nokta[k] = {"model": r["ad"], "arac": r["arac"], "ornek": int(len(r["e_tek"])),
                    "tek": rmse(r["e_tek"]), "x70": rmse(r["e_x70"]),
                    "tek_hareketli": rmse(r["e_tek"], hareket), "x70_hareketli": rmse(r["e_x70"], hareket),
                    "tek_viraj": rmse(r["e_tek"], r["viraj"]), "tek_viraj_kamera_gizli": rmse(r["e_tek_kam"], r["viraj"]),
                    "gaz_yuzde": 100 * rmse(r["e_gaz"]), "fren_yuzde": 100 * rmse(r["e_fren"]),
                    "pedal_dogru_yuzde": 100 * float(r["pedal_dogru"].mean()),
                    "oturum_tek": {r["oturumlar"][s]: rmse(r["e_tek"], r["oturum"] == s) for s in range(S)}}
        nokta[k]["h3_oran"] = nokta[k]["tek_viraj_kamera_gizli"] / nokta[k]["tek_viraj"]

    # --- bootstrap (oturumlar yerine koyarak secilir)
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)]).astype(float)   # (B, S)
    def boot(k, anahtar, m=None):
        se, n = oturum_toplam(R[k], anahtar, S, m)
        return np.sqrt((W @ se) / np.maximum(W @ n, 1))
    ga = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    bK = (boot("K0", "e_tek") + boot("K1", "e_tek")) / 2
    bN = (boot("N0", "e_tek") + boot("N1", "e_tek")) / 2
    h1 = (nokta["K0"]["tek"] + nokta["K1"]["tek"]) / 2
    h2 = h1 - (nokta["N0"]["tek"] + nokta["N1"]["tek"]) / 2
    h2_ga = ga(bK - bN)
    sonuc = {
        "H1": {"olcu": "tekerlek acisi RMSE, tum ornekler, 2 komutlu tohumun ortalamasi", "deger": h1, "ga95": ga(bK),
               "hedef": HEDEF_H1, "kabul": bool(h1 <= HEDEF_H1),
               "tohumlar": [nokta["K0"]["tek"], nokta["K1"]["tek"]],
               "x70_ikincil": (nokta["K0"]["x70"] + nokta["K1"]["x70"]) / 2,
               "hareketli": (nokta["K0"]["tek_hareketli"] + nokta["K1"]["tek_hareketli"]) / 2},
        "H2": {"olcu": "komutlu - komutsuz (tekerlek acisi RMSE, 2 tohum ortalamasi)", "deger": h2, "ga95": h2_ga,
               "kabul": bool(h2 < 0 and h2_ga[1] < 0)},
        "H3": {"olcu": "viraj RMSE kamera gizli / normal (tekerlek acisi), her komutlu tohum", "esik": ESIK_H3,
               "oranlar": [nokta["K0"]["h3_oran"], nokta["K1"]["h3_oran"]],
               "kabul": bool(min(nokta["K0"]["h3_oran"], nokta["K1"]["h3_oran"]) >= ESIK_H3)},
        "modeller": nokta,
    }

    f = lambda v: f"{v:.2f}"
    s = [f"MILESTONE 2 SON OLCUM | {args.veri} ({args.etiket}) | OSF: {args.osf}"
         + ("  | TOHUM TOPLULUGU: iki tohumun ciktilari ortalandi (K0=K1=topluluk, N0=N1=topluluk)" if args.topluluk else ""),
         f"oturumlar: {', '.join(R['K0']['oturumlar'])} | ornek: {nokta['K0']['ornek']} | bootstrap: {B} (oturum bazli)", "",
         f"H1  komutlu ortalama = {f(h1)} der (%95 GA {f(sonuc['H1']['ga95'][0])}-{f(sonuc['H1']['ga95'][1])}), hedef <= {HEDEF_H1}"
         f"  -> {'DESTEKLENDI' if sonuc['H1']['kabul'] else 'DESTEKLENMEDI'}",
         f"     tohumlar: {f(nokta['K0']['tek'])} / {f(nokta['K1']['tek'])} | x70 (ikincil): {f(sonuc['H1']['x70_ikincil'])}"
         f" | hareketli ornekler: {f(sonuc['H1']['hareketli'])}",
         f"H2  komutlu - komutsuz = {h2:+.2f} der (%95 GA {h2_ga[0]:+.2f} / {h2_ga[1]:+.2f})"
         f"  -> {'DESTEKLENDI' if sonuc['H2']['kabul'] else 'DESTEKLENMEDI'}",
         f"H3  viraj kamera gizli / normal: {f(sonuc['H3']['oranlar'][0])} / {f(sonuc['H3']['oranlar'][1])} (esik {ESIK_H3})"
         f"  -> {'DESTEKLENDI' if sonuc['H3']['kabul'] else 'DESTEKLENMEDI'}", "",
         f"   {'kod':<4} {'model':<62} {'tek':>6} {'x70':>6} {'tek_har':>8} {'viraj':>6} {'gaz%':>5} {'fren%':>5} {'pedal%':>6}"]
    for k in R:
        n = nokta[k]
        s.append(f"   {k:<4} {n['model']:<62} {f(n['tek']):>6} {f(n['x70']):>6} {f(n['tek_hareketli']):>8} {f(n['tek_viraj']):>6}"
                 f" {n['gaz_yuzde']:5.1f} {n['fren_yuzde']:5.1f} {n['pedal_dogru_yuzde']:6.1f}")
    s += ["", "   OTURUM BAZINDA (tekerlek acisi RMSE)"]
    for ad in R["K0"]["oturumlar"]:
        s.append(f"   {ad:<34} " + "  ".join(f"{k} {f(nokta[k]['oturum_tek'][ad])}" for k in R))
    print("\n".join(s))
    klasor = os.path.join(args.cikti, args.etiket + ("_deneme" if args.deneme else ""))
    os.makedirs(klasor, exist_ok=True)
    with open(os.path.join(klasor, "son_olcum.txt"), "w", encoding="utf-8") as fp:
        fp.write("\n".join(s) + "\n")
    with open(os.path.join(klasor, "son_olcum.json"), "w", encoding="utf-8") as fp:
        json.dump({"veri": args.veri, "etiket": args.etiket, "osf": args.osf, "bootstrap": B, **sonuc}, fp, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {klasor}")


if __name__ == "__main__":
    main()
