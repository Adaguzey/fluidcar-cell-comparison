# Does the recurrent cell matter?

Code, results and pre-registration material for the paper

> Çalta, Z. Y., & Güzey, H. M. (2026). *Does the recurrent cell matter? A parameter-matched, pre-registered comparison of liquid and gated recurrent cells in shadow-mode driver-mimic models under missing frames, distribution shift and uncertainty.* Submitted to *Expert Systems* (Wiley), special issue "Safe and Trustworthy Autonomous Systems in Real-World Environments".

The work was carried out in the FLUIDCAR project (Horizon Europe, Grant Agreement No. 101297156). Pre-registration: https://osf.io/rzd7k (27 November 2026).

## What is compared

Four recurrent cells — CfC (closed-form continuous-time, `ncps`), LSTM, GRU and a memoryless control — in an otherwise identical camera-based driver-mimic model (shared visual encoder, fusion layer, head, loss, optimiser, data and training recipe), matched in cell parameter count at four budgets (about 27 k, 37 k, 58 k and 99 k parameters), three or four random seeds per configuration, 34 trained models in total. Evaluation on CARLA Town05 sessions never seen in training, under clean input, random frame removal, pixel noise, night and rain subsets, face-and-plate anonymisation, a camera-occlusion check and Monte Carlo dropout uncertainty. Five hypotheses were pre-registered; a sealed test set was evaluated exactly once after public registration.

## Layout

```
code/                         Python and shell scripts exactly as run on the training machine (NVIDIA DGX Spark)
  egit.py                     training (data loading, data rules, augmentation, epoch selection)
  model.py                    the shared architecture and the four interchangeable cells
  hucre_test.py               parameter counts and matching (Tables 4 and S1)
  golge_degerlendir.py        shadow-mode evaluation helpers used by the scripts below
  makale_olcum.py             evaluation suite: clean, frame drop, noise, subsets, anonymised copy,
                              camera occlusion, MC dropout (one JSON + one NPZ per model)
  makale_kiyas.py             paired session-level bootstrap, tables and figures from the per-model outputs
  makale_dt_test.py           Δt ablation and standstill analysis (Section 8.3, 8.6, Tables S2–S3)
  son_olcum.py                secondary metrics (pedals, occlusion ratios) for seeds 0–1
  bulanik_kopya.py, egoblur_deneme.py   face-and-plate anonymisation with EgoBlur Gen2
  makale_deneyler19/21/22.sh  training queues that produced the 34 models
  makale_olcum.sh             development-set measurement
  makale_kilitli_test.sh      sealed-set protocol: dry run, manifest, single measurement, post-check
  makale_bulanik.sh           anonymised copies of the Town05 sets
  data_collection_windows/    veri_topla.py (CARLA 0.9.16 recorder), carla_bekle.py and the batch files
                              with the seeds of every Town05 set (selection 601–604, development 901–910,
                              sealed test 801–806 and 811–816); the training set used random seeds
results/
  development_set/            kiyas.txt / kiyas.json (all numbers of Sections 8.1–8.7), ozet.txt,
                              per_model/ (34 × JSON summary + NPZ per-sample predictions)
  sealed_test_set/            the single confirmatory run of 27 Nov 2026: KAYIT.txt (time stamps, script
                              digest), log.txt, ozet.txt, kiyas.txt / kiyas.json (Section 8.8), per_model/
  dt_ablation/                Δt ablation outputs (Table S2)
  manifest/                   SHA-256 manifest of the sealed test set, the 34 checkpoints and the
                              evaluation script, as registered on OSF
figures/                      vector figures of the paper (Figures 1–4) and the sealed-set versions
docs/                         pre-registration addendum as uploaded to OSF
```

File and variable names in the scripts are Turkish (the working language of the project); the README of each script is in its header comment.

## Reproducing

1. **Data.** Install CARLA 0.9.16 and run the batch files in `code/data_collection_windows/` (Epic quality, 20 Hz simulation, 10 Hz logging, `vehicle.seat.leon`, BehaviorAgent expert, 15 traffic vehicles). The seeds of the Town05 sets are in the batch files; the five-map training set was recorded with `veri_topla.py --hava rastgele` without fixed seeds, so an exact re-recording is not possible — its statistics are in Tables 1–2 of the paper.
2. **Training.** `python egit.py --veri <data_v6> --arac hiz,komut --duran_oran 0.5 --dropout 0.1 --hucre {cfc|lstm|gru|yok} --cfc_birim <units> --tohum <seed>`; the exact invocations are in `makale_deneyler*.sh`.
3. **Evaluation.** `bash makale_olcum.sh` (development set) and `bash makale_kilitli_test.sh` (sealed set, see the header for the four modes), then `python makale_kiyas.py` for the bootstrap tables and figures.
4. **Checkpoints and recordings.** The 34 checkpoints (`en_iyi_model.pt`, about 0.8 MB each) and the CARLA recordings (development set 2 GB, sealed test set 2.2 GB) are available from the corresponding author on request; their SHA-256 digests are in `results/manifest/` and on OSF, so any copy can be verified.

Software used: Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0 build), ncps 1.0.1; see `requirements.txt`.

## Licence and acknowledgement

MIT licence (see `LICENSE`).

Funded by the European Union under the Horizon Europe programme, Grant Agreement No. 101297156 (FLUIDCAR). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Innovation Council and SMEs Executive Agency (EISMEA). Neither the European Union nor the granting authority can be held responsible for them.

## Contact

Zeynep Yağmur Çalta — zeynepyagmurcalta@gmail.com (corresponding author)
Hacı Mehmet Güzey — info@adaguzey.com
Ada Güzey Mühendislik Yazılım Mekatronik San. ve Tic. Ltd. Şti., Sivas, Türkiye
