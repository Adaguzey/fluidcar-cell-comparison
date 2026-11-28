"""
FLUIDCAR - hucre_test.py (13 Kasim): model.py'deki hucre secenegini (cfc/lstm/gru/yok) ve dt desteğini kontrol eder,
parametre esitleme tablosunu basar. Egitim yapmaz, GPU gerektirmez (CPU'da ~10 sn).

Calistirma:
    python hucre_test.py                 # kontroller + esitleme tablosu
    python hucre_test.py --model yol.pt  # ek olarak eski bir kayitli modelin aynen yuklendigini dogrular
"""
import argparse, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SurucuModeli, model_kur, parametre_raporu, HUCRELER

p = argparse.ArgumentParser()
p.add_argument("--model", default=None, help="eski bir en_iyi_model.pt (uyumluluk kontrolu)")
args = p.parse_args()
torch.manual_seed(0)
F = 5                                        # hiz + 4 komut sutunu
g = torch.rand(2, 10, 2, 3, 128, 224)
a = torch.rand(2, 10, F)
ok = True

def hucre_param(hucre, birim):
    m = SurucuModeli(F, cfc_birim=birim, hucre=hucre)
    return sum(p.numel() for p in m.cfc.parameters())

print("=== 1) Dort hucre: sekil ve dizi tutarliligi ===")
for h in HUCRELER:
    m = SurucuModeli(F, hucre=h).eval()
    with torch.no_grad():
        y = m(g, a); yd = m(g, a, dizi=True)
    tutarli = torch.allclose(y, yd[:, -1], atol=1e-6)
    r = parametre_raporu(m)
    print(f"  {h:<5} cikis {tuple(y.shape)} dizi {tuple(yd.shape)} son adim tutarli: {tutarli} | "
          f"hucre {r['CfC (liquid cekirdek)']:,} | toplam {r['TOPLAM']:,}")
    ok &= tutarli and y.shape == (2, 3) and yd.shape == (2, 10, 3)

print("=== 2) CfC: dt verilmeyince ve dt=1 verilince ayni sonuc (eski model birebir korunur) ===")
m = SurucuModeli(F, hucre="cfc").eval()
with torch.no_grad():
    B, T, K, C, H, W = g.shape
    x = m.birlestir(torch.cat([m.goz(g.reshape(B * T * K, C, H, W)).reshape(B, T, -1), a], dim=-1))
    h_orj, _ = m.cfc(x)                                   # ncps'in KENDI yolu (eski model: ts = 1.0)
    h_biz = m._hucre(x, torch.ones(B, T))                 # bizim adim adim yolumuz, dt = 1
    h_dt2 = m._hucre(x, torch.full((B, T), 2.0))          # dt = 2: sonuc degismeli
    y0 = m(g, a); y1 = m(g, a, dt=torch.ones(B, T))
ayni = torch.allclose(h_orj, h_biz, atol=1e-5) and torch.allclose(y0, y1, atol=1e-6)
farkli = not torch.allclose(h_orj, h_dt2, atol=1e-6)
print(f"  ncps yolu vs bizim yol (dt=1): ayni={ayni} (en buyuk fark {float((h_orj - h_biz).abs().max()):.2e}) | "
      f"dt=2 sonucu degistiriyor mu: {farkli}")
ok &= ayni and farkli

print("=== 3) LSTM/GRU: dt ek girdi olarak gidiyor (dt=2 sonucu degistirmeli) ===")
for h in ("lstm", "gru"):
    m = SurucuModeli(F, hucre=h).eval()
    with torch.no_grad():
        d = not torch.allclose(m(g, a), m(g, a, dt=torch.full((2, 10), 2.0)), atol=1e-6)
    print(f"  {h}: dt etkili={d}"); ok &= d

print("=== 4) Parametre esitleme tablosu (hucre parametresi; hedef = ayni boyuttaki CfC) ===")
# Formuller (PyTorch): LSTM = 4*(in*h + h*h + 2h), GRU = 3*(in*h + h*h + 2h), in = birlesik + 1 (dt ek girdisi);
# yok = in*h + h, in = birlesik. CfC: gercek modelden sayilir. Formuller asagida bir ornekle gercek modele karsi dogrulanir.
BIRLESIK = 128
formul = {"lstm": lambda h: 4 * ((BIRLESIK + 1) * h + h * h + 2 * h),
          "gru":  lambda h: 3 * ((BIRLESIK + 1) * h + h * h + 2 * h),
          "yok":  lambda h: BIRLESIK * h + h}
for h_, n_ in (("lstm", 71), ("gru", 88), ("yok", 447)):
    gercek = hucre_param(h_, n_)
    if gercek != formul[h_](n_):
        print(f"  !!! {h_} formulu gercek modelle uyusmuyor: formul {formul[h_](n_):,} vs model {gercek:,}"); ok = False
print(f"  {'CfC birim':>9} {'CfC param':>10} | {'LSTM birim':>10} {'param':>8} {'fark%':>6} | "
      f"{'GRU birim':>9} {'param':>8} {'fark%':>6} | {'yok birim':>9} {'param':>8} {'fark%':>6}")
esleme = {}
for birim in (16, 32, 64, 128):
    hedef = hucre_param("cfc", birim)
    satir = f"  {birim:>9} {hedef:>10,} |"
    for h_ in ("lstm", "gru", "yok"):
        en_iyi = min(range(4, 3000), key=lambda n: abs(formul[h_](n) - hedef))
        pr = formul[h_](en_iyi); esleme[(h_, birim)] = en_iyi
        satir += f" {en_iyi:>10} {pr:>8,} {100 * (pr - hedef) / hedef:>+6.1f} |"
    print(satir)
print("  -> egit.py'de: --hucre lstm --cfc_birim <LSTM birim>  (CfC-64 esdegeri: "
      f"lstm {esleme[('lstm', 64)]}, gru {esleme[('gru', 64)]}, yok {esleme[('yok', 64)]})")

if args.model:
    print(f"=== 5) Eski model uyumlulugu: {args.model} ===")
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    ea = ck.get("args", {})
    goz_boyut = int(ea.get("goz_boyut", 64))
    arac_ozellik = ck["model"]["birlestir.0.weight"].shape[1] - 2 * goz_boyut   # kayitli agirliktan okunur
    mm = model_kur(ea, arac_ozellik)
    eksik, fazla = mm.load_state_dict(ck["model"], strict=False)
    print(f"  hucre={mm.hucre_tipi} | eksik anahtar: {list(eksik)} | fazla anahtar: {list(fazla)}")
    ok &= not eksik and not fazla

print("\nSONUC:", "HEPSI TAMAM" if ok else "!!! SORUN VAR, yukaridaki satirlara bak")
