# FLUIDCAR - makale_deneyler22.sh (20 Kasim 2026): HAFTA SONU KUYRUGU — ek tohumlar (makale RQ1/RQ3 icin 3. ve 4. tohum)
#
# Neden: referans boyutta CfC-LSTM farki 2 tohumla "fark yok ama esdegerlik kanitlanamadi" cikti (GA [-0.20, +0.05]);
# tohum sayisi 4'e cikinca ortalama daha kararli olur, hafizasiz modelin tohum kararsizligi da daha iyi gorulur.
# Boyut egrisine de 3. tohum eklenir (32/51 seviyesi tek bir kararsiz LSTM tohumuna bagliydi).
#
# Sira (onem sirasina gore; yarida kesilirse en degerli kisim bitmis olur):
#   1) makale_bulanik.sh bitene kadar bekler (ayni anda GPU'ya binmez)
#   2) tohum 2: cfc64, lstm71, gru88, yok448      (~12 saat)
#   3) tohum 3: cfc64, lstm71, gru88, yok448      (~12 saat)
#   4) tohum 2: cfc16, lstm39, cfc32, lstm51, cfc128, lstm105  (~18 saat)
#   Her modelden sonra makale_olcum.py (RQ3-RQ5 paketi, ~1-2 dk; bulanik kopya varsa dahil).
# Ortak ayar makale_deneyler19/21 ile AYNI: --dropout 0.1, veri data_v6, olcum data_gelistirme_v7.
# Kilitli test setine (data_test_v6) ve data_gelistirme_v10'a DOKUNULMAZ.
#
# Calistirma (Spark, ~/fluidcar icinde):
#   nohup bash makale_deneyler22.sh > makale_deneyler22_log.txt 2>&1 &
# Durdurmak icin yalnizca:  pkill -f "bash makale_deneyler22.sh"   (baska kuyruklara dokunmaz)
# Model listesi: sonuclar/makale_hucre_modelleri_ek.txt (ana listeye dokunulmaz)

cd ~/fluidcar
source venv/bin/activate
ORTAK="--dropout 0.1"
KAYIT=sonuclar/makale_hucre_modelleri_ek.txt

echo "===== $(date '+%d.%m %H:%M') MAKALE_DENEYLER22 KUYRUKTA | ortak ayar (sabit): $ORTAK ====="
grep -q '"--hucre"' egit.py || { echo "!!! egit.py eski surum (--hucre yok)"; exit 1; }
grep -q "hucre_tipi" model.py || { echo "!!! model.py eski surum (hucre yok)"; exit 1; }
[ -f makale_olcum.py ] || { echo "!!! makale_olcum.py yok"; exit 1; }

# 1) makale_bulanik.sh (bulaniklastirma + olcum) bitene kadar bekle
while pgrep -f "bash makale_bulanik.sh" >/dev/null; do
  echo "$(date '+%d.%m %H:%M') makale_bulanik.sh suruyor, 10 dk sonra tekrar bakilacak"; sleep 600
done
echo "===== $(date '+%d.%m %H:%M') makale_bulanik.sh bitti, egitimler basliyor ====="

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

egit() {   # $1 = etiket, $2 = tohum, $3 = klasor deseni, $4.. = egit.py argumanlari  -> SON (klasor)
  local ET=$1 TOHUM=$2 DESEN=$3; shift 3
  gpu_bekle
  echo "===== $(date '+%d.%m %H:%M') EGITIM $ET: tohum $TOHUM | $* $ORTAK ====="
  if python egit.py --veri data_v6 --arac hiz,komut --duran_oran 0.5 --tohum $TOHUM "$@" $ORTAK; then
    SON=$(ls -td sonuclar/*${DESEN}*_data_v6_birlesik*_tohum${TOHUM}/ | grep -v deneme | head -1)
    echo "  -> $SON"; echo "$ET tohum$TOHUM $SON ortak: $ORTAK" >> $KAYIT
  else
    echo "!!! EGITIM HATASI: $ET tohum $TOHUM"; SON=""
  fi
}
olc() {   # $1 = etiket, $2 = tohum, $3 = model klasoru  -> makale_olcum.py (RQ3-RQ5), cikti sonuclar/makale_olcum/<etiket>_tohum<N>.json
  [ -n "$3" ] || return
  local B=""; [ -d data_gelistirme_v7_bulanik ] && B="--bulanik_veri data_gelistirme_v7_bulanik"
  gpu_bekle
  echo "===== $(date '+%d.%m %H:%M') MAKALE OLCUMU: $1 tohum $2 ====="
  python makale_olcum.py --model "${3}en_iyi_model.pt" --etiket "${1}_tohum${2}" --veri data_gelistirme_v7 $B || echo "!!! olcum hatasi: $1 tohum $2"
}
tek() {   # $1 = hucre, $2 = birim, $3 = tohum  -> egitir + olcer
  local H=$1 Bm=$2 T=$3 ET="h_${1}${2}" DESEN
  if [ "$H" = "cfc" ]; then DESEN="_cfc${Bm}_do0.1"; else DESEN="_${H}_cfc${Bm}"; fi
  egit $ET $T "$DESEN" --hucre $H --cfc_birim $Bm
  olc  $ET $T "$SON"
}

# Klasor desenleri: egit.py etiketi hucre != cfc ise "_<hucre>", cfc_birim != 64 ise "_cfc<N>", dropout ise "_do<p>", tohum != 0 ise "_tohum<N>" ekler.
echo "===== $(date '+%d.%m %H:%M') 2) REFERANS BOYUT, TOHUM 2 ====="
tek cfc 64 2; tek lstm 71 2; tek gru 88 2; tek yok 448 2
echo "===== $(date '+%d.%m %H:%M') 3) REFERANS BOYUT, TOHUM 3 ====="
tek cfc 64 3; tek lstm 71 3; tek gru 88 3; tek yok 448 3
echo "===== $(date '+%d.%m %H:%M') 4) BOYUT EGRISI, TOHUM 2 ====="
tek cfc 16 2; tek lstm 39 2; tek cfc 32 2; tek lstm 51 2; tek cfc 128 2; tek lstm 105 2

echo "===== OZET (makale_olcum, normal kosul) ====="
cat sonuclar/makale_olcum/ozet.txt 2>/dev/null | grep -E "tohum2|tohum3" || echo "(ozet yok)"
echo "Ek model listesi: $KAYIT"
echo "===== $(date '+%d.%m %H:%M') HEPSI BITTI ====="
