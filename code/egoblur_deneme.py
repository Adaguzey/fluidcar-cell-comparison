"""
FLUIDCAR - egoblur_deneme.py (30 Ekim 2026): EgoBlur Gen2 (yuz + plaka) bizim CARLA goruntulerimizde ne yapiyor?

Sadece EGITIM oturumlarindan (data_v6 split.json 'train') ornek alir. Test setlerine (data_test_v5, data_test_v6) DOKUNMAZ.
Sorular:
  1) Kac yuz / plaka buluyor?  (farkli guven esiklerinde)
  2) Goruntunun yuzde kaci degisiyor?  (bulaniklastirma sonrasi)
  3) Goruntuyu buyutup vermek (detektorler buyuk goruntude egitildi) sonucu degistiriyor mu?
  4) Goruntu basina ne kadar sure?  (Spark'ta; Jetson'u temsil etmez)

Calistirma (Spark'ta, EgoBlur ortaminda):
  source ~/venvs/egoblur/bin/activate
  python ~/fluidcar/egoblur_deneme.py
Cikti: ~/fluidcar/sonuclar/egoblur_deneme/  (rapor.json, ornekler_*.png); ozet ekrana yazilir
"""
import argparse, csv, json, os, random, time

import cv2
import numpy as np
import torch

from gen2.script import constants as K
from gen2.script.predictor import EgoblurDetector, ClassID, PATCH_INSTANCES_FIELDS
from gen2.script.detectron2.export.torchscript_patch import patch_instances

KAYIT_HZ = 10


def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default=os.path.expanduser("~/fluidcar/data_v6"))
    p.add_argument("--modeller", default=os.path.expanduser("~/ego_blur_assets"))
    p.add_argument("--cikti", default=os.path.expanduser("~/fluidcar/sonuclar/egoblur_deneme"))
    p.add_argument("--oturum_basina", type=int, default=6, help="her egitim oturumundan kac kayit (x 2 kamera)")
    p.add_argument("--esik_yuz", type=float, default=None, help="bos = EgoBlur'un normal kamera (camera-rgb) esigi")
    p.add_argument("--esik_plaka", type=float, default=None, help="bos = EgoBlur'un normal kamera (camera-rgb) esigi")
    p.add_argument("--olcek", type=float, default=1.15, help="bulanik elipsin kutuya gore buyuklugu (EgoBlur varsayilani 1.15)")
    p.add_argument("--yigin", type=int, default=16)
    p.add_argument("--isinma", type=float, default=8.0)
    return p.parse_args()


def ornek_sec(args):
    """Egitim oturumlarindan, isinma sonrasi gecerli kayitlardan rastgele ama tekrarlanabilir secim."""
    with open(os.path.join(args.veri, "split.json"), encoding="utf-8") as f:
        train = json.load(f)["train"]
    rnd = random.Random(0)
    secim = []
    for ad in train:
        with open(os.path.join(args.veri, ad, "log.csv"), newline="") as f:
            satirlar = list(csv.DictReader(f))
        uygun = [r for r in satirlar if float(r["valid"]) > 0.5 and float(r["sim_t"]) >= args.isinma]
        for r in rnd.sample(uygun, min(args.oturum_basina, len(uygun))):
            for kam in ("wide", "narrow"):
                secim.append((ad, kam, f"{int(float(r['idx'])):06d}.png"))
    return secim


def bulaniklastir(img, kutular, olcek):
    """Her kutunun icine (olcek kadar buyutulmus) bir elips cizer, elipsin icini guclu Gauss bulaniklastirmasiyla degistirir."""
    cikti = img.copy()
    for x1, y1, x2, y2 in kutular:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w, h = (x2 - x1) * olcek, (y2 - y1) * olcek
        maske = np.zeros(img.shape[:2], np.uint8)
        cv2.ellipse(maske, (int(round(cx)), int(round(cy))), (max(1, int(round(w / 2))), max(1, int(round(h / 2)))),
                    0, 0, 360, 255, -1)
        k = max(3, int(max(w, h)) // 2 * 2 + 1)
        bulanik = cv2.GaussianBlur(img, (k, k), 0)
        cikti[maske > 0] = bulanik[maske > 0]
    return cikti


def main():
    # Modelin ciktisi detectron2'nin "ScriptedInstances1" tipi: Python'a TEK BIR KEZ tanitilmali (sayac 1'den baslar),
    # EgoBlur'un kendi demosu gibi butun is bu blogun icinde yapilir.
    with patch_instances(fields=PATCH_INSTANCES_FIELDS):
        calis()


def calis():
    args = arg_parse()
    os.makedirs(args.cikti, exist_ok=True)
    cihaz = "cuda:0" if torch.cuda.is_available() else "cpu"
    esik_min = float(getattr(K, "MIN_MODEL_SCORE_THRESHOLD_GEN2", 0.0))
    esik_sinif = {"yuz": args.esik_yuz if args.esik_yuz is not None else float(K.FACE_THRESHOLDS_GEN2["camera-rgb"]),
                  "plaka": args.esik_plaka if args.esik_plaka is not None else float(K.LP_THRESHOLDS_GEN2["camera-rgb"])}
    print(f"[esik] bulaniklastirma icin: yuz {esik_sinif['yuz']:.3f}, plaka {esik_sinif['plaka']:.3f} (EgoBlur camera-rgb)")
    print(f"[cihaz] {cihaz} | EgoBlur sabitleri: " +
          ", ".join(f"{k}={getattr(K, k)}" for k in dir(K) if k.isupper()))

    secim = ornek_sec(args)
    goruntuler = [cv2.imread(os.path.join(args.veri, ad, kam, dosya)) for ad, kam, dosya in secim]   # BGR uint8
    assert all(g is not None for g in goruntuler), "okunamayan goruntu var"
    H, W = goruntuler[0].shape[:2]
    print(f"[veri] {len(goruntuler)} goruntu ({len(set(s[0] for s in secim))} egitim oturumu x {args.oturum_basina} kayit x 2 kamera), boyut {W}x{H}")

    # Detektorler buyuk goruntulerle egitildi: bizim kucuk goruntuyu buyutup vermek bulmayi degistiriyor mu?
    ayarlar = [("buyutmesiz", None), ("kisa_kenar_512", {"min_size_test": 512, "max_size_test": 1024}),
               ("egoblur_resmi_1200", {"min_size_test": int(K.RESIZE_MIN_GEN2), "max_size_test": int(K.RESIZE_MAX_GEN2)})]
    esikler = [0.3, 0.5, 0.7, 0.9]
    sonuc = {}
    en_iyi_kutular = None
    for ad, aug in ayarlar:
        sonuc[ad] = {}
        for sinif_ad, sinif, dosya in (("yuz", ClassID.FACE, "ego_blur_face_gen2.jit"),
                                       ("plaka", ClassID.LICENSE_PLATE, "ego_blur_lp_gen2.jit")):
            det = EgoblurDetector(model_path=os.path.join(args.modeller, dosya), device=cihaz, detection_class=sinif,
                                  score_threshold=esik_min, nms_iou_threshold=0.3, image_format="BGR", resize_aug=aug)
            # Kutularla birlikte guven skorlarini da almak icin run() yerine adimlari tek tek cagiriyoruz
            kutular, skorlar, sure = [], [], 0.0
            for i in range(0, len(goruntuler), args.yigin):
                parca = goruntuler[i:i + args.yigin]
                t = torch.from_numpy(np.stack([g.transpose(2, 0, 1) for g in parca])).to(cihaz)
                if cihaz.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.time()
                img_b, orig_hw, model_hw = det.pre_process(t)
                preds = det.inference(img_b)
                b, s = det._post_process(preds, model_input_hw_list=model_hw, target_img_hw_list=orig_hw)
                if cihaz.startswith("cuda"):
                    torch.cuda.synchronize()
                sure += time.time() - t0
                kutular += [np.asarray(x).reshape(-1, 4) for x in b]
                skorlar += [np.asarray(x).reshape(-1) for x in s]
            tum_skor = np.concatenate(skorlar) if skorlar else np.zeros(0)
            r = {"ms_goruntu": 1000 * sure / len(goruntuler),
                 "esik": {str(e): {"tespit": int((tum_skor > e).sum()),
                                   "goruntu_yuzde": 100 * float(np.mean([(sk > e).any() for sk in skorlar]))} for e in esikler}}
            e_s = esik_sinif[sinif_ad]
            r["resmi_esik"] = {"esik": e_s, "tespit": int((tum_skor > e_s).sum()),
                               "goruntu_yuzde": 100 * float(np.mean([(sk > e_s).any() for sk in skorlar]))}
            alan = [((k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1]))[sk > e_s] for k, sk in zip(kutular, skorlar)]
            alan = np.concatenate(alan) if alan else np.zeros(0)
            r["kutu_alan_piksel_medyan"] = float(np.median(alan)) if len(alan) else None
            sonuc[ad][sinif_ad] = r
            sonuc[ad].setdefault("_kutular", {})[sinif_ad] = [k[sk > e_s] for k, sk in zip(kutular, skorlar)]
            print(f"  {ad:<15} {sinif_ad:<6} {r['ms_goruntu']:7.1f} ms/goruntu | " +
                  " | ".join(f"esik {e}: {r['esik'][str(e)]['tespit']} tespit, goruntulerin %{r['esik'][str(e)]['goruntu_yuzde']:.1f}'i"
                             for e in esikler)
                  + f" || RESMI esik {e_s:.2f}: {r['resmi_esik']['tespit']} tespit, goruntulerin %{r['resmi_esik']['goruntu_yuzde']:.1f}'i"
                  + (f", kutu medyan {r['kutu_alan_piksel_medyan']:.0f} piksel" if r['kutu_alan_piksel_medyan'] else ""), flush=True)
            del det
            torch.cuda.empty_cache()

        # Bulaniklastirma: yuz + plaka kutulari birlikte, --esik ile
        degisen = []
        for i, g in enumerate(goruntuler):
            k = np.concatenate([sonuc[ad]["_kutular"]["yuz"][i], sonuc[ad]["_kutular"]["plaka"][i]])
            b = bulaniklastir(g, k, args.olcek) if len(k) else g
            degisen.append(100 * float((b != g).any(axis=2).mean()))
        sonuc[ad]["degisen_piksel_yuzde_ort"] = float(np.mean(degisen))
        sonuc[ad]["degisen_piksel_yuzde_maks"] = float(np.max(degisen))
        sonuc[ad]["degisen_goruntu_yuzde"] = 100 * float(np.mean([d > 0 for d in degisen]))
        print(f"  {ad:<15} bulaniklastirma (resmi esikler): goruntulerin %{sonuc[ad]['degisen_goruntu_yuzde']:.1f}'i degisti, "
              f"degisen piksel ortalama %{sonuc[ad]['degisen_piksel_yuzde_ort']:.3f}, en cok %{sonuc[ad]['degisen_piksel_yuzde_maks']:.2f}")
        if en_iyi_kutular is None or sonuc[ad]["degisen_goruntu_yuzde"] > en_iyi_kutular[1]:
            en_iyi_kutular = (ad, sonuc[ad]["degisen_goruntu_yuzde"])

    # Ornek resimler: en cok tespit yapan ayarla, tespit olan ilk 12 goruntu (sol: kutular, sag: bulanik), 3 kat buyutulmus
    ad = en_iyi_kutular[0]
    satirlar = []
    for i, g in enumerate(goruntuler):
        ky, kp = sonuc[ad]["_kutular"]["yuz"][i], sonuc[ad]["_kutular"]["plaka"][i]
        if len(ky) + len(kp) == 0:
            continue
        sol = g.copy()
        for kk, renk in ((ky, (0, 0, 255)), (kp, (255, 0, 0))):
            for x1, y1, x2, y2 in kk:
                cv2.rectangle(sol, (int(x1), int(y1)), (int(x2), int(y2)), renk, 1)
        sag = bulaniklastir(g, np.concatenate([ky, kp]), args.olcek)
        satirlar.append(cv2.resize(np.hstack([sol, sag]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
        if len(satirlar) == 12:
            break
    if satirlar:
        cv2.imwrite(os.path.join(args.cikti, f"ornekler_{ad}.png"), np.vstack(satirlar))
        print(f"  ornek resim: ornekler_{ad}.png ({len(satirlar)} goruntu; kirmizi = yuz, mavi = plaka)")
    else:
        print("  hicbir ayarda tespit yok, ornek resim yazilmadi")

    for a in sonuc:
        sonuc[a].pop("_kutular", None)
    with open(os.path.join(args.cikti, "rapor.json"), "w", encoding="utf-8") as f:
        json.dump({"goruntu_sayisi": len(goruntuler), "boyut": [W, H], "esik": esik_sinif, "olcek": args.olcek,
                   "oturumlar": sorted(set(s[0] for s in secim)), "sonuc": sonuc}, f, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {args.cikti}")


if __name__ == "__main__":
    main()
