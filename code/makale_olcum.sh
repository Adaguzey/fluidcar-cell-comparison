# FLUIDCAR - makale_olcum.sh (20 Kasim 2026): makale olcum paketi (RQ3-RQ5), egitim yok
#   1) kod kontrolu: tek model, --deneme (ilk 600 ornek, 3 MC gecisi, ~1 dk)
#   2) tam olcum: makale_hucre_modelleri.txt'deki 16 model, data_gelistirme_v7 (+ bulanik kopya varsa)
# Calistirma (Spark, ~/fluidcar icinde):  nohup bash makale_olcum.sh > makale_olcum_log.txt 2>&1 &
# Sure: model basina ~3-8 dk (goz ozellikleri bir kez cikarilir) -> toplam ~1-2 saat. GPU mesgulse bekler.
cd ~/fluidcar
source venv/bin/activate
LISTE=sonuclar/makale_hucre_modelleri.txt
[ -f "$LISTE" ] || { echo "!!! $LISTE yok"; exit 1; }
B=""; [ -d data_gelistirme_v7_bulanik ] && B="--bulanik_veri data_gelistirme_v7_bulanik"
gpu_mesgul() {
  local isler kullanim
  isler=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v -i -E "xorg|gnome" | grep .)
  kullanim=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
  [ -n "$isler" ] || [ "${kullanim:-0}" -gt 15 ]
}
while gpu_mesgul; do echo "$(date '+%d.%m %H:%M') GPU mesgul, 5 dk sonra tekrar"; sleep 300; done

echo "===== $(date '+%d.%m %H:%M') 1) DENEME (kod kontrolu) ====="
ILK=$(head -1 $LISTE | awk '{print $3}')en_iyi_model.pt
python makale_olcum.py --model "$ILK" --etiket deneme_cfc64_t0 --veri data_gelistirme_v7 --deneme $B || { echo "!!! deneme basarisiz, tam olcum yapilmadi"; exit 1; }

echo "===== $(date '+%d.%m %H:%M') 2) TAM OLCUM: 16 model ====="
python makale_olcum.py --liste $LISTE --veri data_gelistirme_v7 $B
echo "===== $(date '+%d.%m %H:%M') HEPSI BITTI | ozet: sonuclar/makale_olcum/ozet.txt ====="
