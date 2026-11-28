"""
FLUIDCAR - makale_dt_test.py (23 Kasim 2026): iki kucuk olcum, egitim yok (~30 sn/model).

 1) Δt ablasyonu (RQ3 mekanizmasi): kare kaybinda modele gercek Δt yerine Δt = 1 verilir, yani bosluk yokmus gibi.
    CfC: kapali-form dinamik Δt'yi gormez; LSTM/GRU: ek girdi (Δt-1) hep 0 olur. Gercek Δt ile Δt=1 arasindaki fark,
    Δt bilgisinin katkisidir. Hafizasiz modelde Δt yoktur (iki kosul ayni cikar).
 2) Durus tahminleri: normal kosulda tahmin ve hedef tekerlek acilari kaydedilir; duran (hiz < 1 km/h) orneklerde
    ortalama tahmin / hedef / RMSE, oturum bazinda (hafizasiz modelin tohum farkini aciklamak icin).

Kullanim (Spark, ~/fluidcar icinde, venv acik):
  python makale_dt_test.py --liste sonuclar/makale_hucre_modelleri.txt --liste sonuclar/makale_hucre_modelleri_ek.txt \
      --veri data_gelistirme_v7 --sadece_referans
Cikti: sonuclar/makale_dt/<etiket>.json + .npz, sonuclar/makale_dt/ozet.txt
"""
import argparse, csv, json, os, sys, time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import model_kur                                                                 # noqa: E402
from egit import arac_secimi, ARAC_SUTUNLARI, ISINMA_SN, tekerlek_acisi                      # noqa: E402
from golge_degerlendir import veri_yukle                                                    # noqa: E402
from makale_olcum import kodla, tahmin, hata_tek, rmse, kare_maskeleri, desen_to_ofset_dt   # noqa: E402

REFERANS_ONEK = ("h_cfc64_", "h_lstm71_", "h_gru88_", "h_yok448_")
ORANLAR = (0.30, 0.50)
B_BOOT = 10000


def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--liste", action="append", default=[], help="model listesi (birden cok verilebilir)")
    p.add_argument("--model", action="append", default=[], help="tek model yolu (en_iyi_model.pt)")
    p.add_argument("--etiket", default=None)
    p.add_argument("--veri", required=True)
    p.add_argument("--cikti", default=os.path.expanduser("~/fluidcar/sonuclar/makale_dt"))
    p.add_argument("--sadece_referans", action="store_true", help="yalniz cfc64 / lstm71 / gru88 / yok448")
    p.add_argument("--duran_hiz", type=float, default=1.0)
    return p.parse_args()


def oturum_boot(e2_a, e2_b, oturum, S, rng):
    """Oturum-duzeyi eslestirilmis bootstrap: RMSE(b) - RMSE(a) farkinin %95 araligi."""
    sa = np.bincount(oturum, weights=e2_a, minlength=S); sb = np.bincount(oturum, weights=e2_b, minlength=S)
    n = np.bincount(oturum, minlength=S).astype(np.float64)
    idx = rng.integers(0, S, size=(B_BOOT, S))
    d = np.sqrt(sb[idx].sum(1) / n[idx].sum(1)) - np.sqrt(sa[idx].sum(1) / n[idx].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    args = arg_parse()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isler = []
    for i, m in enumerate(args.model):
        isler.append((m, args.etiket if (args.etiket and len(args.model) == 1) else f"model{i}"))
    for L in args.liste:
        with open(L, encoding="utf-8") as f:
            for satir in f:
                par = satir.split()
                if len(par) >= 3 and par[2].startswith("sonuclar/"):
                    isler.append((os.path.join(par[2], "en_iyi_model.pt"), f"{par[0]}_{par[1]}"))
    if args.sadece_referans:
        isler = [(y, e) for y, e in isler if e.startswith(REFERANS_ONEK)]
    if not isler:
        sys.exit("model yok (--liste / --model)")
    os.makedirs(args.cikti, exist_ok=True)
    print(f"[makale dt test] {len(isler)} model | veri {args.veri}", flush=True)
    onbellek, ozet = {}, []
    rng = np.random.default_rng(0)
    for yol, etiket in isler:
        t0 = time.time()
        try:
            kayit = torch.load(os.path.expanduser(yol), map_location=cihaz, weights_only=False)
            ea = kayit.get("args", {})
            T, ileri = int(ea.get("pencere", 10)), int(ea.get("ileri", 0))
            secilen = arac_secimi(ea.get("arac", ",".join(ARAC_SUTUNLARI)))
            model = model_kur(ea, max(1, len(secilen))).to(cihaz)
            model.load_state_dict(kayit["model"]); model.eval()
            hucre = getattr(model, "hucre_tipi", "cfc")
            anahtar = (tuple(secilen), T, ileri)
            if anahtar not in onbellek:
                ns = SimpleNamespace(veri=args.veri, oturum=None, deneme=False, isinma=ISINMA_SN, komut_ham=False)
                D, sonlar, adlar = veri_yukle(ns, T, secilen, ileri, cihaz)
                uz = []
                for ad in adlar:
                    with open(os.path.join(args.veri, ad, "log.csv"), newline="") as f:
                        uz.append(sum(1 for _ in csv.DictReader(f)))
                oturum = np.searchsorted(np.cumsum(uz), sonlar + ileri, side="right")
                onbellek[anahtar] = (D, sonlar, adlar, oturum)
            D, sonlar, adlar, oturum = onbellek[anahtar]
            S = len(adlar)
            hi = sonlar + ileri
            y = D["hedef"][torch.as_tensor(hi, device=cihaz)].cpu().numpy()
            hiz = D["hiz"][torch.as_tensor(hi, device=cihaz)].cpu().numpy()
            arac = D["arac"]
            duran = hiz < args.duran_hiz

            F = kodla(model, D["img"])
            tam_of = list(range(-(T - 1), 1)); tam_dt = [1.0] * T
            p_n = tahmin(model, F, arac, sonlar, tam_of, tam_dt)
            e2_n = hata_tek(p_n, y, hiz)
            R = {"etiket": etiket, "model": yol, "hucre": hucre, "birim": int(ea.get("cfc_birim", 64)), "veri": args.veri,
                 "normal": rmse(e2_n), "kare": {}}
            npz = {"hiz": hiz, "oturum": oturum, "hata_normal": np.sqrt(e2_n).astype(np.float32)}

            # 1) Δt ablasyonu
            for oran in ORANLAR:
                gruplar = kare_maskeleri(T, oran, len(sonlar), 0)
                P_t = np.zeros_like(p_n); P_s = np.zeros_like(p_n)
                for desen, idx in gruplar.items():
                    idx = np.asarray(idx); of, dt = desen_to_ofset_dt(desen, T)
                    P_t[idx] = tahmin(model, F, arac, sonlar[idx], of, dt)
                    P_s[idx] = tahmin(model, F, arac, sonlar[idx], of, [1.0] * len(of))
                e2_t = hata_tek(P_t, y, hiz); e2_s = hata_tek(P_s, y, hiz)
                lo, hi_ = oturum_boot(e2_t, e2_s, oturum, S, rng)
                ad = f"kare_%{int(oran * 100)}"
                R["kare"][ad] = {"dt_gercek": rmse(e2_t), "dt_sabit": rmse(e2_s), "fark_sabit_eksi_gercek": rmse(e2_s) - rmse(e2_t),
                                 "fark_ga": [lo, hi_], "artis_gercek": rmse(e2_t) - rmse(e2_n), "artis_sabit": rmse(e2_s) - rmse(e2_n)}
                npz[f"hata_{ad}_dt"] = np.sqrt(e2_t).astype(np.float32); npz[f"hata_{ad}_dt1"] = np.sqrt(e2_s).astype(np.float32)

            # 2) durus tahminleri
            aci_p = tekerlek_acisi(p_n[:, 0], hiz); aci_y = tekerlek_acisi(y[:, 0], hiz)
            npz["tahmin_aci_normal"] = aci_p.astype(np.float32); npz["hedef_aci"] = aci_y.astype(np.float32)
            R["duran"] = {"oran": float(duran.mean()), "rmse": rmse(e2_n, duran), "tahmin_ort": float(aci_p[duran].mean()),
                          "tahmin_mutlak_ort": float(np.abs(aci_p[duran]).mean()), "hedef_mutlak_ort": float(np.abs(aci_y[duran]).mean()),
                          "oturum": {}}
            for s, ad in enumerate(adlar):
                m = duran & (oturum == s)
                if m.any():
                    R["duran"]["oturum"][ad] = {"rmse": rmse(e2_n, m), "tahmin_ort": float(aci_p[m].mean()),
                                                "tahmin_mutlak_ort": float(np.abs(aci_p[m]).mean()), "hedef_mutlak_ort": float(np.abs(aci_y[m]).mean()),
                                                "n": int(m.sum())}
            R["sure_sn"] = round(time.time() - t0, 1)
            with open(os.path.join(args.cikti, f"{etiket}.json"), "w", encoding="utf-8") as fp:
                json.dump(R, fp, indent=2, ensure_ascii=False)
            np.savez_compressed(os.path.join(args.cikti, f"{etiket}.npz"), **npz)
            k30, k50 = R["kare"]["kare_%30"], R["kare"]["kare_%50"]
            en_kotu = max(R["duran"]["oturum"].items(), key=lambda kv: kv[1]["rmse"])
            print(f"  {etiket:<18} normal {R['normal']:.3f} | kare30 dt {k30['dt_gercek']:.3f} / dt=1 {k30['dt_sabit']:.3f}"
                  f" | kare50 dt {k50['dt_gercek']:.3f} / dt=1 {k50['dt_sabit']:.3f} (fark {k50['fark_sabit_eksi_gercek']:+.3f} GA [{k50['fark_ga'][0]:+.3f},{k50['fark_ga'][1]:+.3f}])"
                  f" | duran RMSE {R['duran']['rmse']:.3f}, |tahmin| {R['duran']['tahmin_mutlak_ort']:.2f}, |hedef| {R['duran']['hedef_mutlak_ort']:.2f}"
                  f" | en kotu duran oturum {en_kotu[0].split('_')[-1]} {en_kotu[1]['rmse']:.2f} (|tahmin| {en_kotu[1]['tahmin_mutlak_ort']:.2f})"
                  f" | {R['sure_sn']} sn", flush=True)
            ozet.append((etiket, hucre, R["normal"], k30["dt_gercek"], k30["dt_sabit"], k50["dt_gercek"], k50["dt_sabit"],
                         k50["fark_sabit_eksi_gercek"], k50["fark_ga"][0], k50["fark_ga"][1], R["duran"]["rmse"], R["duran"]["tahmin_mutlak_ort"]))
            del F; torch.cuda.empty_cache()
        except Exception as e:
            print(f"!!! {etiket} hata: {type(e).__name__}: {e}", flush=True)

    print("\n===== OZET: kare kaybinda gercek Δt vs Δt=1 (tekerlek acisi RMSE, derece) =====")
    print(f"{'etiket':<18} {'hucre':<5} {'normal':>7} {'k30 dt':>7} {'k30 dt1':>8} {'k50 dt':>7} {'k50 dt1':>8} {'fark50':>7} {'GA':>17} {'duranRMSE':>9} {'|tahmin|':>8}")
    for o in ozet:
        print(f"{o[0]:<18} {o[1]:<5} {o[2]:>7.3f} {o[3]:>7.3f} {o[4]:>8.3f} {o[5]:>7.3f} {o[6]:>8.3f} {o[7]:>+7.3f} [{o[8]:+.3f},{o[9]:+.3f}] {o[10]:>9.3f} {o[11]:>8.2f}")
    # hucre bazinda ortalama
    print("\n--- hucre ortalamasi (tohumlar uzerinden) ---")
    for h in ("cfc", "lstm", "gru", "yok"):
        g = [o for o in ozet if o[1] == h]
        if g:
            a = np.array([[o[2], o[5], o[6], o[7]] for o in g])
            print(f"  {h:<5} ({len(g)} tohum) normal {a[:,0].mean():.3f} | kare50 gercek dt {a[:,1].mean():.3f} | kare50 dt=1 {a[:,2].mean():.3f} | fark {a[:,3].mean():+.3f}")
    with open(os.path.join(args.cikti, "ozet.txt"), "a", encoding="utf-8") as fp:
        for o in ozet:
            fp.write("\t".join(str(x) for x in o) + "\n")


if __name__ == "__main__":
    main()
