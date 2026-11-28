# FLUIDCAR - makale_deneyler21.sh (17 Kasim 2026): BOYUT EGRISI — CfC vs LSTM, esit parametrede 4 boyut (makale RQ2)
#
# Soru: model kuculdukce hangi hucre daha az bozuluyor? (On kayit H-A2: 64 -> 16 birimde CfC'nin RMSE artisi LSTM'den kucuk.)
# Esit parametre ciftleri (hucre_test.py, 13 Kasim):
#   CfC 16 = 26.816 <-> LSTM 39 = 26.520 | CfC 32 = 37.120 <-> LSTM 51 = 37.128 | CfC 128 = 98.944 <-> LSTM 105 = 99.120
#   (CfC 64 <-> LSTM 71 makale_deneyler19'da egitildi; burada tekrar egitilmez.)
# Bu betik: 3 boyut x 2 hucre x 2 tohum = 12 model (~3 saat/model, kucukler biraz hizli) + her ciftin v7 olcumu.
# Ortak ayar makale_deneyler19 ile AYNI: --dropout 0.1 (sabit). Veri data_v6, olcum data_gelistirme_v7.
# Kilitli test setine (data_test_v6) ve data_gelistirme_v10'a DOKUNULMAZ.
#
# Calistirma (Spark, ~/fluidcar icinde):
#   nohup bash makale_deneyler21.sh > makale_deneyler21_log.txt 2>&1 &
# GPU'da baska is varsa bekler (en fazla 24 saat), bosalinca baslar. Sure: ~36 saat GPU.
# Sira: once en kucuk boyutlar (asil soru orada), sonra 128.

cd ~/fluidcar
source venv/bin/activate
ORTAK="--dropout 0.1"
KAYIT=sonuclar/makale_hucre_modelleri.txt

echo "===== $(date '+%d.%m %H:%M') MAKALE_DENEYLER21 KUYRUKTA | ortak ayar (sabit): $ORTAK ====="
grep -q '"--hucre"' egit.py || { echo "!!! egit.py eski surum (--hucre yok)"; exit 1; }
grep -q "hucre_tipi" model.py || { echo "!!! model.py eski surum (hucre yok)"; exit 1; }
python hucre_test.py | tail -3 | grep -q "HEPSI TAMAM" || { echo "!!! hucre_test.py gecemedi"; python hucre_test.py; exit 1; }
echo "hucre_test.py: HEPSI TAMAM"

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

egit() {   # $1 = etiket, $2 = tohum, $3 = klasor deseni, $4.. = egit.py argumanlari  -> SON (klasor)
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
cift() {   # $1 = hucre (cfc|lstm), $2 = birim  -> iki tohum egitir, olcer
  local H=$1 B=$2 ET="h_${1}${2}" DESEN
  if [ "$H" = "cfc" ]; then DESEN="_cfc${B}_do0.1"; else DESEN="_${H}_cfc${B}"; fi
  egit $ET 0 "$DESEN" --hucre $H --cfc_birim $B; local M0="${SON}en_iyi_model.pt"
  egit $ET 1 "$DESEN" --hucre $H --cfc_birim $B; local M1="${SON}en_iyi_model.pt"
  olc  $ET "$M0" "$M1"
}

# Klasor desenleri: egit.py etiketi hucre != cfc ise "_<hucre>", cfc_birim != 64 ise "_cfc<N>", dropout ise "_do<p>" ekler.
echo "===== $(date '+%d.%m %H:%M') BOYUT 16 / 39 ====="
cift cfc 16;  cift lstm 39
echo "===== $(date '+%d.%m %H:%M') BOYUT 32 / 51 ====="
cift cfc 32;  cift lstm 51
echo "===== $(date '+%d.%m %H:%M') BOYUT 128 / 105 ====="
cift cfc 128; cift lstm 105

echo "===== OZET BOYUT EGRISI (H1: iki tohum ortalamasi, tekerlek acisi) | ortak ayar: $ORTAK ====="
for E in h_cfc16 h_lstm39 h_cfc32 h_lstm51 h_cfc64 h_lstm71 h_cfc128 h_lstm105; do
  echo "--- $E"; grep -h -A1 "^H1" sonuclar/gelistirme_v7_olcum/$E/son_olcum.txt 2>/dev/null || echo "(yok)"
done
echo "Model listesi: $KAYIT"
echo "===== $(date '+%d.%m %H:%M') HEPSI BITTI ====="
