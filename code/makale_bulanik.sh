# FLUIDCAR - makale_bulanik.sh (20 Kasim 2026): gelistirme setinin EgoBlur (yuz+plaka) kopyasini uretir,
# sonra makale_olcum.sh'i yeniden calistirir (bulanik kosul dahil, 16 model, ~15-20 dk).
# Calistirma (Spark):  cd ~/fluidcar && nohup bash makale_bulanik.sh > makale_bulanik_log.txt 2>&1 &
# Takip:               tail -f ~/fluidcar/makale_bulanik_log.txt
cd ~/fluidcar
K=data_gelistirme_v7; H=${K}_bulanik
[ -d "$K" ] || { echo "!!! $K yok"; exit 1; }
[ -f bulanik_kopya.py ] || { echo "!!! bulanik_kopya.py yok"; exit 1; }
[ -d ~/venvs/egoblur ] || { echo "!!! ~/venvs/egoblur yok"; exit 1; }
gpu_mesgul() {
  local isler kullanim
  isler=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v -i -E "xorg|gnome" | grep .)
  kullanim=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
  [ -n "$isler" ] || [ "${kullanim:-0}" -gt 15 ]
}
while gpu_mesgul; do echo "$(date '+%d.%m %H:%M') GPU mesgul, 5 dk sonra tekrar"; sleep 300; done

OT=$(ls -d $K/20*/ | xargs -n1 basename | paste -sd,)
echo "===== $(date '+%d.%m %H:%M') 1) BULANIK KOPYA: $K -> $H ($(echo "$OT" | tr ',' '\n' | wc -l) oturum) ====="
source ~/venvs/egoblur/bin/activate
python bulanik_kopya.py --kaynak "$K" --hedef "$H" --oturum "$OT" || { echo "!!! bulaniklastirma basarisiz, olcum yapilmadi"; exit 1; }
deactivate
echo "===== $(date '+%d.%m %H:%M') 2) OLCUM, bulanik dahil (makale_olcum.sh) ====="
bash makale_olcum.sh
echo "===== $(date '+%d.%m %H:%M') makale_bulanik BITTI ====="
