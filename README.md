# CrispyNachos — Round 2 SpO₂ Prototype (`train_spo2_v3.py`)

Local Round 2 SpO₂ training, evaluation, trained ensemble weights, and real-time webcam prototype built around **RAC-Net v3** (`train_spo2_v3.py`, 14,532 parameters per head; 217,980 parameters for a 15-head ensemble).

> **Important status — DO NOT submit any model below as a working SpO₂ estimator.**
> Training ran correctly and all saved checkpoints load cleanly, **but none of the trained models can read SpO₂ yet**: every single model has a **higher MAE than always answering the training-fold median**. Heart rate (Round 1 `OmniPhysNet`) remains the strong result. On simulated recordings with a true SpO₂ signal, the main model outputs approximately `98.4%` nearly constantly.

---

## Why the Current Models Failed

1. **Missing hospital clinical data (biggest gap):** The organizers' Sri Ramachandra Hospital clinical cohort (`192` recordings with an `SpO2` column in Round 1) was **not available locally** and was **not used** in any run below.
2. **Full MCD-rPPG coverage tested (`599` / `600` subjects), locked split caveat remains:** Earlier runs covered only `108` of `~600` MCD-rPPG subjects (`587` videos). New full-cohort runs (`full600_A_mcd_both`, `full600_B_mcd_ratios`) cover **`599` subjects (`3,493` recordings, `1,182` sessions)** and **still lose to guessing the median** (`0.898` and `0.900` vs. `0.863`). Round 1's pre-cached `1,754`-video `mcd_real` / `mcd_real_extra` cache was not present in this workspace, so **locked Round 1 MCD people were NOT removed from training for these saved models.**
3. **Training loss bias:** `SmoothL1(beta=0.5)` on a heavily left-skewed target (`mcd`: `mean = 97.59%`, `median = 98.0%`, `43.8%` at `99.0%`) pushed predictions **`+0.36%` to `+0.60%` above the mean**, adding error vs. the median. Fixing the loss alone is only expected to bring error roughly level with the median, not clearly beat it.

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `train_spo2_v3.py` | Round 2 `SpO2Head` v3 training & `--apply` evaluation script (pooled optical ratios + 1D-CNN AC trace network, 5 subject-wise folds × 3 seeds) |
| `scripts/extract_mcd_rppg.py` | Multi-camera `C6_MCD_rPPG` 8-zone raw un-bandpassed RGB + `ppg_wave` extractor (CLI flags for paths; no hard-coded drives) |
| `scripts/extract_all_datasets.py` | Multi-dataset extractor covering `C1_DLCN` (`779` clips), `Patial C1_PhysDrive` (`6` sessions), and `MPU-rPPG` (`3` `.mp4` sessions) with CLI flags and disk-space safety guard |
| `scripts/audit_other_datasets.py` | Aggregate-only dataset schema & SpO₂ column auditor (`--data-root`) |
| `scripts/run_round2_tests.py` | Verification script (CLI flags; 1 disjoint ITA bin per subject via median `ITA°`) |
| `scripts/live_camera_demo.py` | Local browser-based live webcam test server (`http://127.0.0.1:8765`, CLI flags for `--repo-dir` and `--runs-root`) |
| `models/` | Saved POS-anchored 5-fold × 3-seed ensembles (earlier runs + `step4_*` + full-cohort `full600_*`: `.pt` checkpoints, `report.json`, and `shrink_k.json`) |
| `results/round2_comprehensive_test_report.json` | Aggregate verification JSON (no row-level patient IDs) |

*Raw videos, `.npz` feature caches, pulse anchors, `labels*.csv`, and `oof_predictions.csv` are intentionally excluded via `.gitignore`.*

---

## Datasets Used (Local Aggregate Inventory)

| Source | Recordings | Unique Subjects | Sessions | Mean / Median / Range | `< 95%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C6_MCD_rPPG`** (`mcd`, full cohort — `full600_*`) | `3,493` | `599` | `1,182` | — / `98.0%` / `[86.0, 99.0]` | `59` |
| **`C6_MCD_rPPG`** (`mcd`, earlier subset) | `587` | `108` | `199` | `97.59%` / `98.0%` / `[86.0, 99.0]` | `59` |
| **`C1_DLCN`** (`dlcn`) | `779` | `98` | `779` | `97.12%` / `97.0%` / `[87.5, 99.0]` | `17` |
| **`Patial C1_PhysDrive`** (`physdrive`) | `6` | `1` | `6` | — / `97.5%` / `[97.0, 98.0]` | `0` |
| **`MPU-rPPG`** (`mpu`, `.mp4` subset) | `3` | `3` | `3` | `97.0%` / `97.0%` / `[97.0, 97.0]` | `0` |

*`Sample_2` (`264` `.avi` clips) and `Contactless Sp02` (`1` `.mp4`) had no paired label files and were excluded. The organizers' `192` hospital recordings were not present in this workspace.*

---

## Full-Cohort MCD-rPPG Runs (599 People, Safe Fallback `k`)

Default `train_spo2_v3.py` settings, POS pulse anchor, nested out-of-fold safe fallback `final = median + k * (model - median)` (`k ∈ [0, 1]`, step `0.05`). No DLCN, PhysDrive, or MPU data.

| Model (`models/<name>/`) | `n` (subj) | Parts | MAE (med) | RMSE | Within-source *r* | Raw Skill (95% CI) | PR-only Skill | Red `+20%` | `k` (folds / all) | Final Skill | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full600_A_mcd_both`** | `3,493` (`599`) | `both` | `0.898` (`0.863`) | `1.318` | `+0.109` | `-0.040` (`[-0.068, -0.016]`) | `-0.007` | `+0.051` | `[0, 0, 0, 0, 0]` / **`0.0`** | `0.000` | **FAIL** |
| **`full600_B_mcd_ratios`** | `3,493` (`599`) | `ratios` | `0.900` (`0.863`) | `1.317` | `+0.051` | `-0.044` (`[-0.068, -0.021]`) | `-0.007` | `+0.029` | `[0, 0, 0, 0, 0]` / **`0.0`** | `0.000` | **FAIL** |
| `step4_A_mcd_both` *(108 subj)* | `587` (`108`) | `both` | `1.251` (`1.225`) | `2.055` | `+0.171` | `-0.022` (`[-0.067, +0.018]`) | `-0.162` | `+0.091` | `[0, 0, 0, 0, 0]` / **`0.0`** | `0.000` | **FAIL** |
| `step4_B_mcd_ratios` *(108 subj)* | `587` (`108`) | `ratios` | `1.262` (`1.225`) | `2.113` | `+0.042` | `-0.031` (`[-0.058, -0.005]`) | `-0.162` | `-0.011` | `[0, 0, 0, 0, 0]` / **`0.0`** | `0.000` | **FAIL** |

*Note: Lower raw MAE on the full cohort (`0.898` vs. `1.251`) reflects the cohort having far more healthy `98–99%` recordings (`median MAE = 0.863` vs. `1.225`), not better SpO₂ skill. Both full-cohort runs fail three of four acceptance gates (raw skill CI below `0`, worse than pulse-rate-only control, and wrong-sign red-pulse probe).*

---

## Leak-Free POS-Anchored OOF Leaderboard (Earlier 108–210 Subject Runs)

> **Invalid runs removed:** The two earlier `omni`-anchored runs (`v3_omni_both` and `v3_omni_ratios`) are **invalid and removed** from `models/` because their pulse-waveform inputs came from Round 1 networks that had trained on MCD recordings.

| Model (`models/<name>/`) | `n` (subj) | Parts | MAE (med) | RMSE / ARMS | Bias | Bland–Altman 95% LoA | Pooled *r*¹ | Within-source *r* (`mcd` / `dlcn`) | Skill (95% CI) | PR-only skill | Cov95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_full_mcddlcn_both`** | `1,366` (`206`) | `both` | `1.143` (`1.102`) | `1.713` | `+0.400` | `[-2.865, +3.666]` | `+0.139`¹ | **`+0.052` / `-0.040`** | `-0.037` (`[-0.070, -0.004]`) | `-0.051` | `94.4%` |
| `v3_mcddlcn_pos_network` | `782` (`206`) | `network` | `1.227` (`1.185`) | `1.937` | `+0.361` | `[-3.373, +4.094]` | `+0.176`¹ | `+0.109` / `+0.108` | `-0.035` (`[-0.064, -0.010]`) | `-0.122` | `92.3%` |
| `v3_mcddlcn_pos_both` | `782` (`206`) | `both` | `1.229` (`1.185`) | `1.954` | `+0.408` | `[-3.339, +4.155]` | `+0.160`¹ | `+0.053` / `+0.129` | `-0.037` (`[-0.065, -0.012]`) | `-0.122` | `92.3%` |
| `v3_all_pos_both` | `791` (`210`) | `both` | `1.205` (`1.176`) | `1.933` | `+0.386` | `[-3.328, +4.100]` | `+0.169`¹ | `+0.076` / `+0.132` | `-0.025` (`[-0.049, -0.005]`) | `-0.118` | `91.9%` |
| `v3_all_pos_ratios` | `791` (`210`) | `ratios` | `1.206` (`1.176`) | `1.952` | `+0.451` | `[-3.275, +4.176]` | `+0.141`¹ | `+0.021` / `-0.128` | `-0.025` (`[-0.042, -0.010]`) | `-0.118` | `91.8%` |
| `v3_pos_both` | `587` (`108`) | `both` | `1.252` (`1.225`) | `2.056` | `+0.474` | `[-3.452, +4.399]` | `+0.169` | `+0.169` / — | `-0.022` (`[-0.068, +0.017]`) | `-0.162` | `93.0%` |
| `v3_pos_ratios` | `587` (`108`) | `ratios` | `1.262` (`1.225`) | `2.113` | `+0.592` | `[-3.388, +4.572]` | `+0.042` | `+0.042` / — | `-0.031` (`[-0.058, -0.005]`) | `-0.162` | `90.6%` |

¹ **Pooled *r* caveat:** Correlation `+0.139` comes mostly from the two datasets having different medians (`mcd` `98.0%` vs. `dlcn` `97.0%`). **Within each dataset, `v3_full_mcddlcn_both` correlation is `-0.040` (`dlcn`) and `+0.052` (`mcd`).**

---

## Verification Gates & Diagnostic Limits

| Gate / Check | Result | Bar | Status |
| :--- | :--- | :--- | :---: |
| **Parameter budget** | `14,532`/head × `15` = `217,980` | `≤ 250,000` | **PASS** |
| **Efficiency / RTF** (`15` heads) | CPU `54.67 ms` / 30s (`RTF = 0.00182`) · CUDA `91.64 ms` (`10.89 MB` VRAM) | `RTF ≤ 0.5` | **PASS** |
| **Primary SpO₂ skill** | **Every model lost to guessing the median** (best: `-0.022` `[-0.068, +0.017]`) | CI low `> 0.0` | **FAIL** |
| **vs. pulse-rate-only control** | `v3_full`: `-0.037` vs `-0.051` · `v3_pos_both`: `-0.022` vs `-0.162` | Better than PR-only **and** median | **Both worse than median** |
| **R-pulse `+20%` sensitivity probe** | `v3_full`: `+0.025` (`MEAN_COLLAPSE`) · `network`: `+0.061` · `pos_both`: `+0.090` (`WRONG_SIGN`) | Clearly negative | **FAIL** |
| **Low light / low res / low fps / mask** | Max trace-level added error `+0.006` | CI upper `< 0.2` | **not shown**² |
| **Skin tone (`C2` ITA binning)** | Earlier per-recording binning summed to `445` people across `206` unique subjects | Disjoint bins, `±25%` rel | **lighting-confounded**³ |
| **ARMS context** *(ISO 80601-2-61, NOT certification)* | `v3_full`: `1.713%` *(median alone is already close)* | `≤ 3.0%` context | Context only |

² **Not shown:** These four tests were simulated on extracted colour traces (not degraded raw videos), and near-constant predictions anchored near the median pass any delta test trivially.  
³ **Skin-tone limit (disjoint 1-bin-per-subject recomputation below):** Per-recording `ITA°` previously put the same person into multiple bins (`445` total vs. `206` unique people). Giving each person **one** group using their median `ITA°` across recordings gives exact total `206`, **but low-light `C1_DLCN` clips still push dark recordings into `VI` — so this measure tracks lighting/exposure as well as skin tone**:

| Disjoint Median `ITA°` Bin | Recordings | Unique Subjects | MAE (`v3_full_mcddlcn_both`) |
| :--- | :---: | :---: | :---: |
| `II (41..55]` *(underpowered)* | `24` | `4` | `0.537` |
| `III (28..41]` | `33` | `6` | `1.579` |
| `IV (10..28]` | `170` | `31` | `1.375` |
| `V (-30..10]` | `286` | `53` | `1.191` |
| `VI (<=-30)` *(includes low-light clips)* | `765` | `101` | `1.067` |
| `Unknown` (`L* < 12`) | `88` | `11` | `1.196` |
| **Total** | **`1,366`** | **`206`** | **`1.143`** |

---

## Quick Usage

```bash
pip install -r requirements.txt

# 1. Synthetic sanity check
python train_spo2_v3.py --selftest

# 2. Train on local labels.csv (file, subject, session, source, spo2, condition, anchor)
python train_spo2_v3.py --labels path/to/labels.csv --out runs/v3 --parts both --steps 600 --windows 3 --seeds 3

# 3. Evaluate a frozen run on unseen subjects
python train_spo2_v3.py --labels path/to/unseen.csv --apply models/v3_full_mcddlcn_both

# 4. Run diagnostic script (pass paths via CLI flags)
python scripts/run_round2_tests.py --repo-dir path/to/SPC-RRU --runs-root path/to/runs

# 5. Launch live webcam prototype (http://127.0.0.1:8765)
python scripts/live_camera_demo.py --repo-dir path/to/SPC-RRU --runs-root models
```
