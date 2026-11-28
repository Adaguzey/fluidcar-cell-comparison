#!/usr/bin/env python3
"""makale_kiyas.py - makale_olcum.py ciktilarindan (h_*.npz + h_*.json) hucre kiyaslamasi.

  * Tohumlar dosyalardan bulunur (h_<hucre><birim>_tohum<N>); hucre basina kac tohum varsa o kadar kullanilir.
  * Eslestirilmis oturum-duzeyi bootstrap (ayni oturumlar iki model icin birlikte cekilir):
      - hucre farklari (CfC - LSTM, CfC - GRU, CfC - hafizasiz, LSTM - GRU) her kosulda, %95 GA
      - dayaniklilik farki: (bozuk - normal) artisinin hucreler arasi farki, %95 GA
      - boyut taramasi: her seviyede CfC - LSTM
      - esdegerlik karari: GA tamamen (-esik, +esik) icindeyse "esdeger", 0'i dislarsa "farkli"
  * Tohum tablosu: referans hucrelerde her tohumun normal / kare50 artisi / gurultu10 artisi, ortalama +- std
  * Hafizasiz modelin tohum cokusu: oturum ve duran/hareketli ayrimi
  * Belirsizlik: Spearman yeniden hesabi, secici tahmin egrisi
  * Sekiller: sekil3_boyut, sekil4_bozulma, sekil5_belirsizlik (pdf + png)

Kullanim:
  python3 makale_kiyas.py --klasor <makale_olcum klasoru> --cikti <cikti klasoru> [--B 10000] [--esik 0.1]
"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOSULLAR = ["normal", "kare_%10", "kare_%30", "kare_%50", "gurultu_%5", "gurultu_%10", "bulanik"]
KOSUL_AD = {"normal": "clean", "kare_%10": "frames -10%", "kare_%30": "frames -30%", "kare_%50": "frames -50%",
            "gurultu_%5": "noise 5%", "gurultu_%10": "noise 10%", "bulanik": "anonymised", "normal_mc": "clean"}
AD = {"cfc": "CfC", "lstm": "LSTM", "gru": "GRU", "yok": "Memoryless"}
# Okabe-Ito (renk korlugune guvenli) + isaret + cizgi tipi: kimlik yalniz renge bagli degil
RENK = {"cfc": "#0072B2", "lstm": "#D55E00", "gru": "#009E73", "yok": "#6E6E6E"}
ISARET = {"cfc": "o", "lstm": "s", "gru": "^", "yok": "D"}
CIZGI = {"cfc": "-", "lstm": "--", "gru": "-.", "yok": ":"}
SEVIYE = [("cfc", 16, "lstm", 39), ("cfc", 32, "lstm", 51), ("cfc", 64, "lstm", 71), ("cfc", 128, "lstm", 105)]
REFERANS = [("cfc", 64), ("lstm", 71), ("gru", 88), ("yok", 448)]
TOHUM = {}   # (hucre, birim) -> [tohumlar], yukle() doldurur


def yukle(klasor):
    mod = {}
    for yol in sorted(glob.glob(os.path.join(klasor, "h_*.npz"))):
        ad = os.path.basename(yol)[:-4]
        m = re.match(r"h_(cfc|lstm|gru|yok)(\d+)_tohum(\d+)$", ad)
        if not m:
            continue
        z = np.load(yol)
        key = (m.group(1), int(m.group(2)), int(m.group(3)))
        mod[key] = {"npz": {k: z[k] for k in z.files},
                    "json": json.load(open(yol[:-4] + ".json", encoding="utf-8")), "etiket": ad}
        TOHUM.setdefault(key[:2], []).append(key[2])
    for k in TOHUM:
        TOHUM[k].sort()
    return mod


def oturum_ozet(mod):
    """Her model ve kosul icin oturum basina kare hata toplami ve ornek sayisi."""
    ref = None
    for k, m in mod.items():
        ot = m["npz"]["oturum"]
        if ref is None:
            ref = ot
        elif not np.array_equal(ref, ot):
            print(f"UYARI: {m['etiket']} oturum dizisi referanstan farkli (eslestirme bozulur)")
        S = int(ot.max()) + 1
        m["ozet"] = {}
        for kosul in KOSULLAR + ["normal_mc"]:
            if "hata_" + kosul not in m["npz"]:
                continue
            h = m["npz"]["hata_" + kosul].astype(np.float64)
            m["ozet"][kosul] = (np.bincount(ot, weights=h ** 2, minlength=S), np.bincount(ot, minlength=S).astype(np.float64))
    return int(ref.max()) + 1


def tek_nokta(mod, hucre, birim, t, kosul):
    sse, n = mod[(hucre, birim, t)]["ozet"][kosul]
    return float(np.sqrt(sse.sum() / n.sum()))


def nokta(mod, hucre, birim, kosul):
    return float(np.mean([tek_nokta(mod, hucre, birim, t, kosul) for t in TOHUM[(hucre, birim)]]))


def rmse_boot(sse, n, idx):
    return np.sqrt(sse[idx].sum(1) / n[idx].sum(1))


def hucre_boot(mod, hucre, birim, kosul, idx, tohum=None):
    tl = TOHUM[(hucre, birim)] if tohum is None else (tohum,)
    return np.mean([rmse_boot(*mod[(hucre, birim, t)]["ozet"][kosul], idx) for t in tl], axis=0)


def ga(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def karar(lo, hi, esik):
    if -esik < lo and hi < esik:
        return "esdeger (GA tamamen +-%.2f icinde)" % esik
    if lo > 0 or hi < 0:
        return "farkli (GA 0'i disliyor)"
    return "belirsiz"


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def secici(hata, unc, kesirler):
    sira = np.argsort(unc)  # en emin once
    return np.array([np.sqrt(np.mean(hata[sira[:int(round(f * len(hata)))]] ** 2)) for f in kesirler])


def std1(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klasor", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--B", type=int, default=10000)
    p.add_argument("--esik", type=float, default=0.1)
    p.add_argument("--duran_hiz", type=float, default=1.0, help="km/h; altindaki ornekler 'duran' sayilir")
    args = p.parse_args()
    os.makedirs(args.cikti, exist_ok=True)
    mod = yukle(args.klasor)
    S = oturum_ozet(mod)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, S, size=(args.B, S))
    satir = []
    out = {"B": args.B, "esik": args.esik, "oturum_sayisi": S, "modeller": sorted(m["etiket"] for m in mod.values()),
           "tohumlar": {f"{AD[h]}-{b}": t for (h, b), t in TOHUM.items()}}
    P = lambda s="": (print(s), satir.append(s))

    P(f"=== makale_kiyas | {len(mod)} model | {S} oturum | B={args.B} | esdegerlik esigi {args.esik} deg ===")
    P("  tohumlar: " + ", ".join(f"{AD[h]}-{b}: {len(t)}" for (h, b), t in sorted(TOHUM.items())))

    # 0) Saglama: npz'den RMSE, json 'tek' ile ayni mi
    P("\n--- 0) Saglama (npz RMSE vs json tek, normal kosul) ---")
    for k in sorted(mod):
        r = tek_nokta(mod, *k, "normal"); j = mod[k]["json"]["kosullar"]["normal"]["tek"]
        P(f"  {mod[k]['etiket']:<18} npz {r:.4f}  json {j:.4f}  {'OK' if abs(r - j) < 1e-3 else '!! FARK'}")

    # 1) Tohum tablosu (referans boyut)
    P("\n--- 1) Tohum tablosu, referans boyut: normal | artis kare-50% | artis gurultu-10% | anonimlestirme farki ---")
    out["tohum_tablosu"] = {}
    for hucre, birim in REFERANS:
        ad = f"{AD[hucre]}-{birim}"; satirlar = []
        for t in TOHUM[(hucre, birim)]:
            n_ = tek_nokta(mod, hucre, birim, t, "normal")
            k50 = tek_nokta(mod, hucre, birim, t, "kare_%50") - n_
            g10 = tek_nokta(mod, hucre, birim, t, "gurultu_%10") - n_
            bl = tek_nokta(mod, hucre, birim, t, "bulanik") - n_ if "bulanik" in mod[(hucre, birim, t)]["ozet"] else float("nan")
            satirlar.append({"tohum": t, "normal": n_, "artis_kare50": k50, "artis_gur10": g10, "fark_bulanik": bl})
            P(f"  {ad:<14} tohum {t}: normal {n_:.3f} | kare50 {k50:+.3f} | gur10 {g10:+.3f} | bulanik {bl:+.4f}")
        A = np.array([[s["normal"], s["artis_kare50"], s["artis_gur10"]] for s in satirlar])
        P(f"  {ad:<14} ORT+-STD ({len(satirlar)} tohum): normal {A[:, 0].mean():.3f}+-{std1(A[:, 0]):.3f} | "
          f"kare50 {A[:, 1].mean():+.3f}+-{std1(A[:, 1]):.3f} | gur10 {A[:, 2].mean():+.3f}+-{std1(A[:, 2]):.3f}")
        out["tohum_tablosu"][ad] = satirlar

    # 2) Referans boyutta hucre farklari
    P("\n--- 2) Referans boyut: hucre farki (A - B), tum tohumlarin ortalamasi, oturum-duzeyi eslestirilmis bootstrap ---")
    ciftler = [(("cfc", 64), ("lstm", 71)), (("cfc", 64), ("gru", 88)), (("cfc", 64), ("yok", 448)), (("lstm", 71), ("gru", 88))]
    out["referans_fark"] = {}
    for A, Bc in ciftler:
        ad = f"{AD[A[0]]}-{A[1]} - {AD[Bc[0]]}-{Bc[1]}"
        P(f"  {ad}  ({len(TOHUM[A])} vs {len(TOHUM[Bc])} tohum)")
        out["referans_fark"][ad] = {}
        for kosul in KOSULLAR:
            d = hucre_boot(mod, *A, kosul, idx) - hucre_boot(mod, *Bc, kosul, idx)
            pa, pb = nokta(mod, *A, kosul), nokta(mod, *Bc, kosul)
            lo, hi = ga(d)
            out["referans_fark"][ad][kosul] = {"A": pa, "B": pb, "fark": pa - pb, "ga": [lo, hi], "karar": karar(lo, hi, args.esik)}
            P(f"    {KOSUL_AD[kosul]:<12} A {pa:.3f}  B {pb:.3f}  fark {pa - pb:+.3f}  GA [{lo:+.3f}, {hi:+.3f}]  -> {karar(lo, hi, args.esik)}")

    # 3) Dayaniklilik farki: (bozuk - normal) artisi, hucreler arasi
    P("\n--- 3) Dayaniklilik: artis (bozuk - normal); fark = artis(A) - artis(B) ---")
    out["dayaniklilik"] = {}
    for A, Bc in ciftler:
        ad = f"{AD[A[0]]}-{A[1]} vs {AD[Bc[0]]}-{Bc[1]}"
        P(f"  {ad}")
        out["dayaniklilik"][ad] = {}
        for kosul in KOSULLAR[1:]:
            artA = hucre_boot(mod, *A, kosul, idx) - hucre_boot(mod, *A, "normal", idx)
            artB = hucre_boot(mod, *Bc, kosul, idx) - hucre_boot(mod, *Bc, "normal", idx)
            ptA = nokta(mod, *A, kosul) - nokta(mod, *A, "normal")
            ptB = nokta(mod, *Bc, kosul) - nokta(mod, *Bc, "normal")
            lo, hi = ga(artA - artB)
            out["dayaniklilik"][ad][kosul] = {"artis_A": ptA, "artis_A_ga": ga(artA), "artis_B": ptB, "artis_B_ga": ga(artB), "fark": ptA - ptB, "ga": [lo, hi]}
            P(f"    {KOSUL_AD[kosul]:<12} artis A {ptA:+.3f} [{ga(artA)[0]:+.3f},{ga(artA)[1]:+.3f}]  artis B {ptB:+.3f} [{ga(artB)[0]:+.3f},{ga(artB)[1]:+.3f}]"
              f"  fark {ptA - ptB:+.3f}  GA [{lo:+.3f}, {hi:+.3f}]  {'<- 0 disinda' if lo > 0 or hi < 0 else ''}")

    # 4) Tohum ciftleri (tutarlilik): CfC-64 - LSTM-71, ayni tohum
    P("\n--- 4) Tohum ciftleri: CfC-64 - LSTM-71, ayni tohum ---")
    out["tohum_ciftleri"] = {}
    for t in TOHUM[("cfc", 64)]:
        if t not in TOHUM[("lstm", 71)]:
            continue
        for kosul in ("normal", "kare_%50", "gurultu_%10"):
            d = hucre_boot(mod, "cfc", 64, kosul, idx, t) - hucre_boot(mod, "lstm", 71, kosul, idx, t)
            lo, hi = ga(d)
            pt = tek_nokta(mod, "cfc", 64, t, kosul) - tek_nokta(mod, "lstm", 71, t, kosul)
            out["tohum_ciftleri"][f"t{t}_{kosul}"] = {"fark": pt, "ga": [lo, hi]}
            P(f"  tohum {t}  {KOSUL_AD[kosul]:<12} fark {pt:+.3f}  GA [{lo:+.3f}, {hi:+.3f}]")
        aC = hucre_boot(mod, "cfc", 64, "kare_%50", idx, t) - hucre_boot(mod, "cfc", 64, "normal", idx, t)
        aL = hucre_boot(mod, "lstm", 71, "kare_%50", idx, t) - hucre_boot(mod, "lstm", 71, "normal", idx, t)
        lo, hi = ga(aC - aL)
        pt = (tek_nokta(mod, "cfc", 64, t, "kare_%50") - tek_nokta(mod, "cfc", 64, t, "normal")) - (tek_nokta(mod, "lstm", 71, t, "kare_%50") - tek_nokta(mod, "lstm", 71, t, "normal"))
        out["tohum_ciftleri"][f"t{t}_artis_kare50"] = {"fark": pt, "ga": [lo, hi]}
        P(f"  tohum {t}  artis kare50 farki {pt:+.3f}  GA [{lo:+.3f}, {hi:+.3f}]")

    # 5) Boyut taramasi
    P("\n--- 5) Boyut taramasi: CfC - LSTM (ayni butce), normal ve kare -50%, artis farki ---")
    out["boyut"] = []
    for hc, bc, hl, bl in SEVIYE:
        dn = hucre_boot(mod, hc, bc, "normal", idx) - hucre_boot(mod, hl, bl, "normal", idx)
        dk = hucre_boot(mod, hc, bc, "kare_%50", idx) - hucre_boot(mod, hl, bl, "kare_%50", idx)
        artC = hucre_boot(mod, hc, bc, "kare_%50", idx) - hucre_boot(mod, hc, bc, "normal", idx)
        artL = hucre_boot(mod, hl, bl, "kare_%50", idx) - hucre_boot(mod, hl, bl, "normal", idx)
        pn = nokta(mod, hc, bc, "normal") - nokta(mod, hl, bl, "normal")
        pk = nokta(mod, hc, bc, "kare_%50") - nokta(mod, hl, bl, "kare_%50")
        ac = nokta(mod, hc, bc, "kare_%50") - nokta(mod, hc, bc, "normal")
        al = nokta(mod, hl, bl, "kare_%50") - nokta(mod, hl, bl, "normal")
        kay = {"seviye": f"CfC-{bc}/LSTM-{bl}", "tohum": [len(TOHUM[(hc, bc)]), len(TOHUM[(hl, bl)])],
               "normal_cfc": nokta(mod, hc, bc, "normal"), "normal_lstm": nokta(mod, hl, bl, "normal"),
               "normal_fark": pn, "normal_ga": ga(dn), "kare50_fark": pk, "kare50_ga": ga(dk),
               "artis_fark": ac - al, "artis_ga": ga(artC - artL),
               "artis_cfc": ac, "artis_cfc_ga": ga(artC), "artis_lstm": al, "artis_lstm_ga": ga(artL)}
        out["boyut"].append(kay)
        P(f"  CfC-{bc:<3}/LSTM-{bl:<3} ({kay['tohum'][0]}/{kay['tohum'][1]} tohum) normal {kay['normal_cfc']:.3f} vs {kay['normal_lstm']:.3f}: {pn:+.3f} GA [{kay['normal_ga'][0]:+.3f},{kay['normal_ga'][1]:+.3f}] -> {karar(*kay['normal_ga'], args.esik)}"
          f" | kare50 {pk:+.3f} GA [{kay['kare50_ga'][0]:+.3f},{kay['kare50_ga'][1]:+.3f}]"
          f" | artis CfC {ac:+.3f} LSTM {al:+.3f} fark {ac - al:+.3f} GA [{kay['artis_ga'][0]:+.3f},{kay['artis_ga'][1]:+.3f}]")

    # 6) Hafizasiz model: tohumlar neden farkli
    P(f"\n--- 6) Hafizasiz-448: oturum ve duran/hareketli (duran: hiz < {args.duran_hiz} km/h) ---")
    out["hafizasiz"] = {}
    anahtarlar = [("yok", 448, t) for t in TOHUM[("yok", 448)]] + [("cfc", 64, TOHUM[("cfc", 64)][0]), ("lstm", 71, TOHUM[("lstm", 71)][0])]
    for key in anahtarlar:
        m = mod[key]; h = m["npz"]["hata_normal"].astype(np.float64); hiz = m["npz"]["hiz"]
        duran = hiz < args.duran_hiz
        r_d = float(np.sqrt(np.mean(h[duran] ** 2))); r_h = float(np.sqrt(np.mean(h[~duran] ** 2)))
        ot = m["json"]["oturum"]
        out["hafizasiz"][m["etiket"]] = {"duran_rmse": r_d, "hareketli_rmse": r_h, "duran_oran": float(duran.mean()),
                                         "oturum": {k: v["tek"] for k, v in ot.items()}}
        P(f"  {m['etiket']:<18} duran RMSE {r_d:.3f} ({duran.mean() * 100:.0f}% ornek)  hareketli RMSE {r_h:.3f}  | oturum: "
          + "  ".join(f"{k.split('_')[-1][:10]} {v['tek']:.2f}" for k, v in ot.items()))

    # 7) Belirsizlik
    P("\n--- 7) Belirsizlik (normal_mc): Spearman yeniden, secici tahmin (tum tohumlarin ortalamasi) ---")
    kesir = np.linspace(1.0, 0.5, 11)
    out["belirsizlik"] = {"kesirler": kesir.tolist(), "secici": {}, "spearman": {}, "ort_unc": {}}
    unc_kosullar = ["normal_mc", "kare_%10", "kare_%30", "kare_%50", "gurultu_%5", "gurultu_%10"]
    for hucre, birim in REFERANS:
        egri = []; rho = []; ortu = {}
        for t in TOHUM[(hucre, birim)]:
            m = mod[(hucre, birim, t)]["npz"]
            egri.append(secici(m["hata_normal_mc"].astype(np.float64), m["unc_normal_mc"], kesir))
            rho.append(spearman(m["unc_normal_mc"], np.abs(m["hata_normal_mc"])))
            for kosul in unc_kosullar:
                ortu.setdefault(kosul, []).append(float(m["unc_" + kosul].mean()))
        egri = np.mean(egri, axis=0)
        ad = f"{AD[hucre]}-{birim}"
        out["belirsizlik"]["secici"][ad] = egri.tolist()
        out["belirsizlik"]["spearman"][ad] = rho
        out["belirsizlik"]["ort_unc"][ad] = {k: float(np.mean(v)) for k, v in ortu.items()}
        P(f"  {ad:<14} Spearman " + " ".join(f"t{t} {r:.2f}" for t, r in zip(TOHUM[(hucre, birim)], rho)) +
          f" | RMSE %100 {egri[0]:.3f} -> %90 {egri[2]:.3f} -> %80 {egri[4]:.3f} -> %50 {egri[-1]:.3f}"
          f" | ort. belirsizlik: " + " ".join(f"{KOSUL_AD[k]} {np.mean(v):.3f}" for k, v in ortu.items()))

    # 8) Kamera gizli (H-A4): viraj RMSE (kamera gizli) / viraj RMSE (normal), model basina; olcut: her hucrede >= 1.5
    P("\n--- 8) Kamera gizli (H-A4): viraj RMSE orani kamera gizli / normal (esik 1.5) ---")
    out["kamera_gizli"] = {}
    for (hucre, birim), tohumlar in sorted(TOHUM.items()):
        oranlar = [mod[(hucre, birim, t)]["json"]["kosullar"].get("kamera_gizli", {}).get("viraj_oran", float("nan")) for t in tohumlar]
        ad = f"{AD[hucre]}-{birim}"
        out["kamera_gizli"][ad] = oranlar
        if all(np.isnan(oranlar)):
            P(f"  {ad:<14} (kamera_gizli kosulu bu olcumde yok)"); continue
        P(f"  {ad:<14} " + " ".join(f"t{t} x{o:.2f}" for t, o in zip(tohumlar, oranlar)) +
          f" | ort x{np.nanmean(oranlar):.2f} | en dusuk x{np.nanmin(oranlar):.2f} -> {'>=1.5 OK' if np.nanmin(oranlar) >= 1.5 else '<1.5'}")

    with open(os.path.join(args.cikti, "kiyas.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(satir) + "\n")
    with open(os.path.join(args.cikti, "kiyas.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=float)

    # ---------------- Sekiller ----------------
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.5, "lines.markersize": 4.5, "axes.grid": True, "grid.alpha": 0.25,
                         "grid.linewidth": 0.5, "legend.frameon": False, "pdf.fonttype": 42})

    def kaydet(fig, ad):
        fig.savefig(os.path.join(args.cikti, ad + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(args.cikti, ad + ".png"), dpi=220, bbox_inches="tight")
        plt.close(fig)

    def tek_rmse(hucre, birim, t, kosul):
        """json: kare kosullari icin 3 maske ortalamasi, digerleri tek."""
        k = mod[(hucre, birim, t)]["json"]["kosullar"][kosul]
        return k.get("tek_3maske_ort", k["tek"])

    # Sekil 3: boyut taramasi
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    x = np.arange(len(SEVIYE))
    etik = [f"{bc} / {bl}" for _, bc, _, bl in SEVIYE]
    for hucre, col, dx in (("cfc", 1, -0.05), ("lstm", 3, 0.05)):
        ort = []
        for i, sv in enumerate(SEVIYE):
            b = sv[col]
            ys = [tek_rmse(hucre, b, t, "normal") for t in TOHUM[(hucre, b)]]
            ax[0].plot([x[i] + dx] * len(ys), ys, ISARET[hucre], mfc="white", mec=RENK[hucre], mew=1.0, alpha=0.8)
            ort.append(np.mean(ys))
        ax[0].plot(x + dx, ort, CIZGI[hucre], color=RENK[hucre], marker=ISARET[hucre], label=AD[hucre])
    for hucre, b, dx in (("gru", 88, 0.16), ("yok", 448, 0.28)):
        ys = [tek_rmse(hucre, b, t, "normal") for t in TOHUM[(hucre, b)]]
        ax[0].plot([x[2] + dx] * len(ys), ys, ISARET[hucre], mfc="white", mec=RENK[hucre], mew=1.0, alpha=0.8)
        ax[0].plot([x[2] + dx], [np.mean(ys)], ISARET[hucre], color=RENK[hucre], label=f"{AD[hucre]}-{b} (ref. budget only)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(etik)
    ax[0].set_xlabel("Cell size: CfC units / LSTM units (matched budget)")
    ax[0].set_ylabel("Front-wheel RMSE (deg), clean input")
    ax[0].set_title("(a) Accuracy vs. cell size", loc="left")
    ax[0].legend(loc="upper left", ncol=1)
    for i, kay in enumerate(out["boyut"]):
        for hucre, kk, dx in (("cfc", "artis_cfc", -0.06), ("lstm", "artis_lstm", 0.06)):
            lo, hi = kay[kk + "_ga"]; m_ = kay[kk]
            ax[1].errorbar(x[i] + dx, m_, yerr=[[m_ - lo], [hi - m_]], fmt=ISARET[hucre], color=RENK[hucre], capsize=2, lw=1.0,
                           label=AD[hucre] if i == 0 else None)
        ax[1].plot([x[i] - 0.06, x[i] + 0.06], [kay["artis_cfc"], kay["artis_lstm"]], color="#BBBBBB", lw=0.8, zorder=0)
    ax[1].axhline(0, color="#888888", lw=0.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(etik)
    ax[1].set_xlabel("Cell size: CfC units / LSTM units (matched budget)")
    ax[1].set_ylabel("RMSE increase at 50% frame drop (deg)")
    ax[1].set_title("(b) Robustness to missing frames vs. cell size", loc="left")
    ax[1].legend(loc="lower right")
    fig.subplots_adjust(wspace=0.3)
    kaydet(fig, "sekil3_boyut")

    # Sekil 4: bozulma egrileri (referans boyut) - temiz girdiye gore ARTIS
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    kare_x = [0, 10, 30, 50]; kare_k = ["normal", "kare_%10", "kare_%30", "kare_%50"]
    gur_x = [0, 5, 10]; gur_k = ["normal", "gurultu_%5", "gurultu_%10"]
    for a, xs, ks, xl, bas in ((ax[0], kare_x, kare_k, "Frames removed from the 1 s window (%)", "(a) Incomplete observation"),
                               (ax[1], gur_x, gur_k, "Pixel noise (% of range)", "(b) Pixel noise")):
        for hucre, birim in REFERANS:
            per = np.array([[tek_rmse(hucre, birim, t, k) - tek_rmse(hucre, birim, t, "normal") for k in ks] for t in TOHUM[(hucre, birim)]])
            for row in per:
                a.plot(xs, row, CIZGI[hucre], color=RENK[hucre], lw=0.7, alpha=0.35)
            a.plot(xs, per.mean(0), CIZGI[hucre], color=RENK[hucre], marker=ISARET[hucre], label=f"{AD[hucre]}-{birim} ({len(per)} seeds)")
        a.axhline(0, color="#888888", lw=0.8)
        a.set_xlabel(xl); a.set_xticks(xs); a.set_title(bas, loc="left")
    ax[0].set_ylabel("RMSE increase over clean input (deg)")
    ax[0].legend(loc="upper left")
    fig.subplots_adjust(wspace=0.3)
    kaydet(fig, "sekil4_bozulma")

    # Sekil 5: belirsizlik
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    for hucre, birim in REFERANS:
        ad = f"{AD[hucre]}-{birim}"
        ax[0].plot(kesir * 100, out["belirsizlik"]["secici"][ad], CIZGI[hucre], color=RENK[hucre], marker=ISARET[hucre], label=ad)
    ax[0].invert_xaxis()
    ax[0].set_xlabel("Samples retained, most certain first (%)")
    ax[0].set_ylabel("RMSE of retained samples (deg)")
    ax[0].set_title("(a) Selective prediction", loc="left")
    ax[0].legend(loc="upper right")
    for a, xs, ks, xl, bas in ((ax[1], kare_x, ["normal_mc", "kare_%10", "kare_%30", "kare_%50"], "Frames removed (%)", "(b) Uncertainty, frame drop"),
                               (ax[2], gur_x, ["normal_mc", "gurultu_%5", "gurultu_%10"], "Pixel noise (%)", "(c) Uncertainty, noise")):
        for hucre, birim in REFERANS:
            ad = f"{AD[hucre]}-{birim}"
            a.plot(xs, [out["belirsizlik"]["ort_unc"][ad][k] for k in ks], CIZGI[hucre], color=RENK[hucre], marker=ISARET[hucre], label=ad)
        a.set_xticks(xs); a.set_xlabel(xl); a.set_title(bas, loc="left")
    ax[1].set_ylabel("Mean predictive uncertainty (deg)")
    fig.subplots_adjust(wspace=0.38)
    kaydet(fig, "sekil5_belirsizlik")
    print(f"\nCikti: {args.cikti}  (kiyas.txt, kiyas.json, sekil3_boyut, sekil4_bozulma, sekil5_belirsizlik)")


if __name__ == "__main__":
    main()
