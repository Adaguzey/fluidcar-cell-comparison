"""
FLUIDCAR - bulanik_kopya.py (30 Ekim 2026): bir veri klasorunun oturumlarini EgoBlur Gen2 ile bulaniklastirip YENI bir
klasore kopyalar. Orijinal veri degismez.

Kural (on kayit b.3): yuz + plaka, EgoBlur'un resmi ayari (goruntu 1200'e buyutulup tespit; esik camera-rgb:
yuz 0.674, plaka 0.745), elips olcegi 1.15, elipsin ici Gauss ile bulaniklastirilir (egoblur_deneme.bulaniklastir).
Her oturuma 'bulaniklastirma.json' yazilir: hangi goruntude hangi kutular bulundu (denetim icin).
Yarida kalirsa tekrar calistirilabilir: yazilmis goruntuler atlanir.

Calistirma (Spark, EgoBlur ortami):
  source ~/venvs/egoblur/bin/activate
  python ~/fluidcar/bulanik_kopya.py --kaynak ~/fluidcar/data_v6 --hedef ~/fluidcar/data_v6_val_bulanik --oturum val
  python ~/fluidcar/bulanik_kopya.py --kaynak ~/fluidcar/data_test_v6 --hedef ~/fluidcar/data_test_v6_bulanik --oturum hepsi
"""
import argparse, json, os, shutil, sys, time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen2.script import constants as K
from gen2.script.predictor import EgoblurDetector, ClassID, PATCH_INSTANCES_FIELDS
from gen2.script.detectron2.export.torchscript_patch import patch_instances
from egoblur_deneme import bulaniklastir

KAMERALAR = ("wide", "narrow")


def arg_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", required=True)
    p.add_argument("--hedef", required=True)
    p.add_argument("--oturum", default="val", help="'val', 'train', 'hepsi' (split.json'a gore) ya da virgulle oturum adlari")
    p.add_argument("--modeller", default=os.path.expanduser("~/ego_blur_assets"))
    p.add_argument("--olcek", type=float, default=1.15)
    p.add_argument("--yigin", type=int, default=16)
    return p.parse_args()


def oturumlar(args):
    with open(os.path.join(args.kaynak, "split.json"), encoding="utf-8") as f:
        s = json.load(f)
    if args.oturum == "hepsi":
        return s["train"] + s["val"]
    if args.oturum in ("train", "val"):
        return s[args.oturum]
    return [o.strip() for o in args.oturum.split(",") if o.strip()]


def tespit(det, goruntuler, cihaz):
    t = torch.from_numpy(np.stack([g.transpose(2, 0, 1) for g in goruntuler])).to(cihaz)
    img_b, orig_hw, model_hw = det.pre_process(t)
    preds = det.inference(img_b)
    kutular, skorlar = det._post_process(preds, model_input_hw_list=model_hw, target_img_hw_list=orig_hw)
    return [np.asarray(k).reshape(-1, 4) for k in kutular]       # _post_process esigi zaten uyguladi


def calis():
    args = arg_parse()
    cihaz = "cuda:0" if torch.cuda.is_available() else "cpu"
    aug = {"min_size_test": int(K.RESIZE_MIN_GEN2), "max_size_test": int(K.RESIZE_MAX_GEN2)}
    esik = {"yuz": float(K.FACE_THRESHOLDS_GEN2["camera-rgb"]), "plaka": float(K.LP_THRESHOLDS_GEN2["camera-rgb"])}
    det = {"yuz": EgoblurDetector(os.path.join(args.modeller, "ego_blur_face_gen2.jit"), cihaz, ClassID.FACE,
                                  esik["yuz"], 0.3, image_format="BGR", resize_aug=aug),
           "plaka": EgoblurDetector(os.path.join(args.modeller, "ego_blur_lp_gen2.jit"), cihaz, ClassID.LICENSE_PLATE,
                                    esik["plaka"], 0.3, image_format="BGR", resize_aug=aug)}
    adlar = oturumlar(args)
    os.makedirs(args.hedef, exist_ok=True)
    print(f"[bulaniklastirma] {args.kaynak} -> {args.hedef} | {len(adlar)} oturum | esik {esik} | cihaz {cihaz}", flush=True)
    t_bas = time.time()
    for n, ad in enumerate(adlar, 1):
        kaynak, hedef = os.path.join(args.kaynak, ad), os.path.join(args.hedef, ad)
        os.makedirs(hedef, exist_ok=True)
        for dosya in os.listdir(kaynak):                         # log.csv, meta.json vb. aynen kopyalanir
            yol = os.path.join(kaynak, dosya)
            if os.path.isfile(yol) and dosya != "goruntu_onbellek.npy":
                shutil.copy2(yol, os.path.join(hedef, dosya))
        kayit = {"esik": esik, "olcek": args.olcek, "resize": aug, "kutular": {}}
        say = {"goruntu": 0, "yuz": 0, "plaka": 0, "degisen_goruntu": 0}
        for kam in KAMERALAR:
            os.makedirs(os.path.join(hedef, kam), exist_ok=True)
            dosyalar = sorted(f for f in os.listdir(os.path.join(kaynak, kam)) if f.endswith(".png"))
            dosyalar = [f for f in dosyalar if not os.path.exists(os.path.join(hedef, kam, f))]
            for i in range(0, len(dosyalar), args.yigin):
                parca = dosyalar[i:i + args.yigin]
                g = [cv2.imread(os.path.join(kaynak, kam, f)) for f in parca]
                ky, kp = tespit(det["yuz"], g, cihaz), tespit(det["plaka"], g, cihaz)
                for f, img, a, b in zip(parca, g, ky, kp):
                    k = np.concatenate([a, b])
                    cv2.imwrite(os.path.join(hedef, kam, f), bulaniklastir(img, k, args.olcek) if len(k) else img)
                    say["goruntu"] += 1; say["yuz"] += len(a); say["plaka"] += len(b); say["degisen_goruntu"] += int(len(k) > 0)
                    if len(k):
                        kayit["kutular"][f"{kam}/{f}"] = {"yuz": a.round(1).tolist(), "plaka": b.round(1).tolist()}
        kayit["sayim"] = say
        with open(os.path.join(hedef, "bulaniklastirma.json"), "w", encoding="utf-8") as f:
            json.dump(kayit, f, indent=1)
        print(f"  [{n}/{len(adlar)}] {ad}: {say['goruntu']} goruntu, {say['yuz']} yuz, {say['plaka']} plaka, "
              f"{say['degisen_goruntu']} goruntu degisti | gecen {(time.time() - t_bas) / 60:.0f} dk", flush=True)
    print("BITTI", flush=True)


if __name__ == "__main__":
    with patch_instances(fields=PATCH_INSTANCES_FIELDS):
        calis()
