#!/bin/bash
# FLUIDCAR - makale_kilitli_test.sh (27 Kasim 2026): makalenin kilitli test olcumu (data_test_v6), BIR KEZ.
# Kullanim (Spark, ~/fluidcar icinde):
#   bash makale_kilitli_test.sh deneme                 -> kod kontrolu: ACIK gelistirme setinde 1 model, --deneme (~1 dk). Test setine dokunmaz.
#   bash makale_kilitli_test.sh hazirlik               -> OLCUM YAPMAZ: bellek/GPU, oturum sayisi, model listesi, SHA-256 manifesti (~3-5 dk).
#   nohup bash makale_kilitli_test.sh olc <OSF linki> > makale_kilitli_test_log.txt 2>&1 &
#                                                      -> tek olcum (~30-60 dk). OSF kayit linki verilmeden calismaz.
#   bash makale_kilitli_test.sh kontrol                -> olcum sonrasi manifesti yeniden hesaplar ve oncekiyle karsilastirir.
# Kurallar: data_test_v6 ve data_test_v6_bulanik'a yazilmaz (yalniz yukleyicinin onbellek dosyasi olusur); mevcut ciktilarin ustune yazilmaz.
cd ~/fluidcar || exit 1
source venv/bin/activate
MOD=$1; OSF=$2
L1=sonuclar/makale_hucre_modelleri.txt
L2=sonuclar/makale_hucre_modelleri_ek.txt
LISTE=sonuclar/makale_hucre_modelleri_tum.txt
CIKTI=sonuclar/makale_olcum_test
MANIFEST=sonuclar/makale_kilitli_test_manifest.txt
BEKLENEN_OLCUM_SHA=91e14d2d928b8d2ebc312ff9aca08ec5ce3db7f05ebce756f4f61565ad2d95f2

manifest_yaz() {   # $1 = cikti dosyasi
  { echo "# data_test_v6 SHA-256 manifesti, $(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "# oturum basina: sirali dosya listesinin sha256 toplamlarinin sha256'si (*.npy onbellek dosyalari haric), dosya sayisi, bayt"
    for v in data_test_v6 data_test_v6_bulanik; do
      for d in "$v"/*/; do
        n=$(find "$d" -type f ! -name '*.npy' | wc -l)
        b=$(find "$d" -type f ! -name '*.npy' -printf '%s\n' | awk '{s+=$1} END{print s+0}')
        h=$(find "$d" -type f ! -name '*.npy' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64)
        echo "$h  $d  dosya=$n  bayt=$b"
      done
    done
    echo "# kod"; sha256sum makale_olcum.py
    echo "# modeller (en_iyi_model.pt)"
    for f in $(awk 'NF>=3{print $3}' "$LISTE"); do sha256sum "${f}en_iyi_model.pt"; done
  } > "$1"
}

case "$MOD" in
deneme)
  ILK=$(awk 'NF>=3{print $3; exit}' "$L1")en_iyi_model.pt
  echo "== kod kontrolu (ACIK gelistirme seti, --deneme): $ILK =="
  python makale_olcum.py --model "$ILK" --etiket deneme_kam --veri data_gelistirme_v7 --deneme --cikti sonuclar/makale_olcum_deneme \
    && echo "== DENEME TAMAM: 'kamera_gizli' satiri ve 'viraj orani' ciktida gorunmeli ==" || echo "!!! deneme basarisiz"
  ;;
hazirlik)
  echo "== $(date -u '+%d.%m %H:%M UTC') HAZIRLIK (olcum yok) =="
  echo "--- bellek / GPU ---"; free -h | head -2
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null
  echo "--- veri ---"
  for d in data_test_v6 data_test_v6_bulanik; do [ -d "$d" ] || { echo "!!! $d yok"; exit 1; }; done
  if [ ! -f data_test_v6/split.json ]; then
    echo "split.json yok -> tum oturumlar 'val' olarak yaziliyor (olcum degil, sadece liste)"
    python - <<'PY'
import json, os
ot = sorted(d for d in os.listdir("data_test_v6") if os.path.isdir(os.path.join("data_test_v6", d)))
json.dump({"aciklama": "kilitli test: hepsi val", "train": [], "val": ot}, open("data_test_v6/split.json", "w"), indent=2)
PY
  fi
  python - <<'PY'
import json
d = json.load(open("data_test_v6/split.json"))
print(f"split.json val: {len(d['val'])} oturum (12 bekleniyor)"); [print("   ", a) for a in d["val"]]
PY
  echo "bulanik kopyadaki oturum sayisi: $(find data_test_v6_bulanik -mindepth 1 -maxdepth 1 -type d | wc -l)"
  du -sh data_test_v6 data_test_v6_bulanik 2>/dev/null
  echo "--- model listesi ---"
  for f in "$L1" "$L2"; do [ -f "$f" ] || { echo "!!! $f yok"; exit 1; }; done
  cat "$L1" "$L2" | awk 'NF>=3' | sort -u > "$LISTE"
  echo "$LISTE: $(wc -l < "$LISTE") model (34 olmali)"
  awk '{print $1"_"$2}' "$LISTE" | sort | tr '\n' ' '; echo
  EKSIK=0; for f in $(awk '{print $3}' "$LISTE"); do [ -f "${f}en_iyi_model.pt" ] || { echo "!!! eksik model: ${f}en_iyi_model.pt"; EKSIK=1; }; done
  [ $EKSIK = 0 ] && echo "34 model dosyasinin hepsi yerinde."
  echo "--- kod ---"
  H=$(sha256sum makale_olcum.py | cut -c1-64); echo "makale_olcum.py sha256: $H"
  [ "$H" = "$BEKLENEN_OLCUM_SHA" ] && echo "  on kayit ekindeki surumle AYNI" || echo "  !!! on kayit ekindeki surumden FARKLI -> once yeni makale_olcum.py'yi Spark'a kopyala"
  [ -e "$CIKTI" ] && echo "!!! DIKKAT: $CIKTI zaten var -> daha once olcum yapilmis olabilir"
  echo "--- SHA-256 manifesti (birkac dakika) ---"
  manifest_yaz "$MANIFEST"
  cat "$MANIFEST"
  echo "== HAZIRLIK BITTI. Manifest: $MANIFEST  (OSF'ye ek dosya olarak yukle) =="
  ;;
olc)
  [ -n "$OSF" ] || { echo "!!! OSF kayit linki gerekli:  bash makale_kilitli_test.sh olc https://osf.io/XXXXX"; exit 1; }
  [ -f "$LISTE" ] && [ -f "$MANIFEST" ] || { echo "!!! once: bash makale_kilitli_test.sh hazirlik"; exit 1; }
  [ -e "$CIKTI" ] && { echo "!!! $CIKTI zaten var. Kilitli test BIR kez yapilir. Teknik hata sonrasi tekrar icin klasoru yeniden adlandirin (mv $CIKTI ${CIKTI}_hatali_1) ve sebebini on kayit ekinin degisiklik kaydina yazin."; exit 1; }
  H=$(sha256sum makale_olcum.py | cut -c1-64)
  [ "$H" = "$BEKLENEN_OLCUM_SHA" ] || { echo "!!! makale_olcum.py on kayittaki surumden farkli ($H). Durduruldu."; exit 1; }
  mkdir -p "$CIKTI"
  { echo "OSF: $OSF"; echo "baslangic: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"; echo "makale_olcum.py sha256: $H"; echo "liste: $(wc -l < "$LISTE") model"; } > "$CIKTI/KAYIT.txt"
  echo "== $(date -u '+%d.%m %H:%M UTC') KILITLI TEST OLCUMU BASLADI: $(wc -l < "$LISTE") model, data_test_v6 + bulanik, cikti $CIKTI =="
  python makale_olcum.py --liste "$LISTE" --veri data_test_v6 --bulanik_veri data_test_v6_bulanik --cikti "$CIKTI" 2>&1 | tee "$CIKTI/log.txt"
  echo "bitis: $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> "$CIKTI/KAYIT.txt"
  echo "json sayisi: $(ls "$CIKTI"/*.json 2>/dev/null | wc -l) (34 olmali)" | tee -a "$CIKTI/KAYIT.txt"
  echo "== $(date -u '+%d.%m %H:%M UTC') BITTI: $CIKTI (ozet.txt, KAYIT.txt, log.txt) =="
  ;;
kontrol)
  manifest_yaz "${MANIFEST%.txt}_sonra.txt"
  if diff <(grep -v '^#' "$MANIFEST") <(grep -v '^#' "${MANIFEST%.txt}_sonra.txt") > /dev/null; then
    echo "manifest AYNI: olcum oncesi ve sonrasi veri/model dosyalari degismedi."
  else
    echo "!!! manifest FARKLI:"; diff <(grep -v '^#' "$MANIFEST") <(grep -v '^#' "${MANIFEST%.txt}_sonra.txt")
  fi
  ;;
*)
  echo "kullanim: bash makale_kilitli_test.sh {deneme|hazirlik|olc <OSF linki>|kontrol}"; exit 1 ;;
esac
