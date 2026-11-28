# FLUIDCAR - makale_deneyler19.sh (14 Kasim 2026): HUCRE KARSILASTIRMASI (makale) — kuyrugun yeniden kurulmus hali
#
# Gecmis: deneyler19.sh adi WP3 sohbetinin betigiyle cakisti ve kuyruk 14 Kasim 09:31'de olduruldu. O sirada baslayan
#   CfC-64 tohum 0 egitimi (PID 538420, 08:46, --dropout 0.1) yasiyor; bu betik once onun bitmesini bekler, uretti modeli
#   bulur ve kalan 7 modelden devam eder. Bundan sonra makale betikleri "makale_" onekiyle adlandirilir.
#
# Deney: CfC'yi esit parametre butcesinde klasik hucrelerle karsilastirmak (on kayit: esdegerlik esigi 0,1 der).
#   Tek degisken ortadaki hucre; kodlayici, veri (data_v6), kurallar ve hiperparametreler AYNI.
#   Parametre esitleme (hucre_test.py): CfC-64 = 57.728 <-> LSTM-71 = 57.368, GRU-88 = 57.816, yok-448 = 57.792.
#   ORTAK AYAR: "--dropout 0.1" — 14 Kasim sabahi deneyler18 sonucuna gore secildi (taban gecilmedi); kosan CfC modeli
#   bu ayarla egitildigi icin SABIT, bir daha secilmez.
# Asama 1: CfC-64 (tohum 0 hazir, tohum 1 egitilir) ve LSTM-71 x2 -> v7 olcumu. Asama 2: GRU-88 x2, yok-448 x2 -> v7 olcumu.
# Olcum: data_gelistirme_v7, son_olcum.py --gelistirme (eski kullanim; WP3'un --topluluk eklemesi bizi etkilemez).
# Kilitli test setine (data_test_v6) ve data_gelistirme_v10'a DOKUNULMAZ.
#
# Calistirma (Spark, ~/fluidcar icinde):
#   nohup bash makale_deneyler19.sh > makale_deneyler19_log.txt 2>&1 &
# Sure: 7 model x ~3 saat + olcumler (~22 saat), PID 538420 bittikten sonra.

cd ~/fluidcar
source venv/bin/activate
ORTAK="--dropout 0.1"
BEKLENEN_PID=538420
KAYIT=sonuclar/makale_hucre_modelleri.txt

echo "===== $(date '+%d.%m %H:%M') MAKALE_DENEYLER19 KUYRUKTA | ortak ayar (sabit): $ORTAK ====="
grep -q '"--hucre"' egit.py || { echo "!!! egit.py eski surum (--hucre yok)"; exit 1; }
grep -q "hucre_tipi" model.py || { echo "!!! model.py eski surum (hucre yok)"; exit 1; }
python hucre_test.py | tail -3 | grep -q "HEPSI TAMAM" || { echo "!!! hucre_test.py gecemedi"; python hucre_test.py; exit 1; }
echo "hucre_test.py: HEPSI TAMAM"

if kill -0 $BEKLENEN_PID 2>/dev/null; then
  echo "$(date '+%d.%m %H:%M') PID $BEKLENEN_PID (CfC-64 tohum 0) hala calisiyor, bitmesi bekleniyor"
  while kill -0 $BEKLENEN_PID 2>/dev/null; do sleep 60; done
  echo "$(date '+%d.%m %H:%M') PID $BEKLENEN_PID bitti"
else
  echo "$(date '+%d.%m %H:%M') PID $BEKLENEN_PID calismiyor (bitmis olmali)"
fi

gpu_mesgul() {
  local isler kullanim
  isler=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v -i -E "xorg|gnome" | grep .)
  kullanim=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
  [ -n "$isler" ] || [ "${kullanim:-0}" -gt 15 ]
}
gpu_bekle() {
  local BEKLEME=0
  while [ $BEKLEME -lt 288 ]; do      # en fazla 24 saat bekler
    if gpu_mesgul; then
      sleep 60
      if gpu_mesgul; then
        echo "$(date '+%d.%m %H:%M') Spark'ta baska bir is calisiyor, 5 dk sonra tekrar bakilacak"
        sleep 240; BEKLEME=$((BEKLEME + 1)); continue
      fi
    fi
    break
  done
}

bul() { local d; d=$(ls -d sonuclar/$1_*/ 2>/dev/null | head -1); [ -n "$d" ] && [ -f "${d}en_iyi_model.pt" ] || { echo "!!! model yok: $1"; exit 1; }; echo "${d}en_iyi_model.pt"; }
N0=$(bul 20261106_094934) || exit 1   # taban komutsuz tohum 0 (son_olcum H2 icin ister)
N1=$(bul 20261106_124807) || exit 1   # taban komutsuz tohum 1

# ---- CfC-64 tohum 0: 14 Kasim 08:46'da baslayan egitimin klasoru (sabah 08:xx damgali, dropout 0.1, tohum eki yok)
CFC0=$(ls -td sonuclar/20261114_08*_do0.1_data_v6_birlesik/ 2>/dev/null | grep -v -E "tohum|deneme|_lstm|_gru|_yok" | head -1)
if [ -z "$CFC0" ] || [ ! -f "${CFC0}en_iyi_model.pt" ]; then
  echo "!!! CfC-64 tohum 0 modeli bulunamadi (sonuclar/20261114_08*_do0.1_data_v6_birlesik/en_iyi_model.pt). Elle bak."; exit 1
fi
echo "CfC-64 tohum 0 (hazir): $CFC0"
echo "h_cfc64 tohum0 $CFC0 ortak: $ORTAK" >> $KAYIT

egit() {   # $1 = etiket, $2 = tohum, $3 = klasor deseni, $4.. = egit.py argumanlari  -> SON (klasor) degiskenine yazar
  local ET=$1 TOHUM=$2 DESEN=$3; shift 3
  gpu_bekle
  echo "===== $(date '+%d.%m %H:%M') EGITIM $ET: tohum $TOHUM | $* $ORTAK ====="
  if python egit.py --veri data_v6 --arac hiz,komut --duran_oran 0.5 --tohum $TOHUM "$@" $ORTAK; then
    SON=$(ls -td sonuclar/*${DESEN}*_data_v6_birlesik*/ | grep -v deneme | head -1)
    echo "  -> $SON"; echo "$ET tohum$TOHUM $SON ortak: $ORTAK" >> $KAYIT
  else
    echo "!!! EGITIM HATASI: $ET tohum $TOHUM"; SON=""
  fi
}
olc() {   # $1 = etiket, $2 = tohum0 modeli, $3 = tohum1 modeli
  gpu_bekle
  echo "===== $(date '+%d.%m %H:%M') GELISTIRME OLCUMU (v7): $1 ====="
  python son_olcum.py --veri data_gelistirme_v7 --gelistirme --komutlu "$2" "$3" --komutsuz "$N0" "$N1" \
    --etiket $1 --cikti sonuclar/gelistirme_v7_olcum || echo "!!! olcum hatasi: $1"
}

# Klasor desenleri: egit.py etiketi hucre != cfc ise "_<hucre>", cfc_birim != 64 ise "_cfc<N>", dropout ise "_do<p>" ekler.
echo "===== $(date '+%d.%m %H:%M') ASAMA 1: CfC-64 tohum 1, LSTM-71 x2 ====="
egit h_cfc64 1 "_do0.1" --hucre cfc --cfc_birim 64;        CFC1="${SON}en_iyi_model.pt"
olc  h_cfc64 "${CFC0}en_iyi_model.pt" "$CFC1"
egit h_lstm71 0 "_lstm_cfc71" --hucre lstm --cfc_birim 71; L0="${SON}en_iyi_model.pt"
egit h_lstm71 1 "_lstm_cfc71" --hucre lstm --cfc_birim 71; L1="${SON}en_iyi_model.pt"
olc  h_lstm71 "$L0" "$L1"

echo "===== $(date '+%d.%m %H:%M') ASAMA 1 BITTI, ASAMA 2: GRU-88 x2, yok-448 x2 ====="
egit h_gru88 0 "_gru_cfc88" --hucre gru --cfc_birim 88;    G0="${SON}en_iyi_model.pt"
egit h_gru88 1 "_gru_cfc88" --hucre gru --cfc_birim 88;    G1="${SON}en_iyi_model.pt"
olc  h_gru88 "$G0" "$G1"
egit h_yok448 0 "_yok_cfc448" --hucre yok --cfc_birim 448; Y0="${SON}en_iyi_model.pt"
egit h_yok448 1 "_yok_cfc448" --hucre yok --cfc_birim 448; Y1="${SON}en_iyi_model.pt"
olc  h_yok448 "$Y0" "$Y1"

echo "===== OZET (H1: iki tohum ortalamasi, tekerlek acisi; esdegerlik esigi 0,1 der) | ortak ayar: $ORTAK ====="
for E in yeni_filtreli h_cfc64 h_lstm71 h_gru88 h_yok448; do
  echo "--- $E"; grep -h -A1 "^H1" sonuclar/gelistirme_v7_olcum/$E/son_olcum.txt 2>/dev/null || echo "(yok)"
done
echo "Model listesi: $KAYIT"
echo "===== $(date '+%d.%m %H:%M') HEPSI BITTI ====="
