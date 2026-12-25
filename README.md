# IEEE SP Cup 2027 — Round 2 (SpO₂ / RAC-Net v3)

Local Round 2 SpO₂ training, evaluation, trained ensemble weights, and real-time webcam prototype built around **RAC-Net v3** (`train_spo2_v3.py`, 14,532 parameters per head; 217,980 parameters for a 15-head ensemble).

> **Research disclaimer:** This repository is a research prototype for the IEEE Signal Processing Cup 2027 and is **not** a medical device. On public consumer-RGB video cohorts (`MCD-rPPG` + `C1_DLCN`), the current SpO₂ models do **not** yet pass the positive-skill gate over the median baseline or the negative red-pulse optical sensitivity check. All results are reported honestly below.

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `train_spo2_v3.py` | Round 2 `SpO2Head` v3 training & `--apply` evaluation script (pooled optical ratios + 1D-CNN AC trace network, 5 subject-wise folds × 3 seeds) |
| `scripts/extract_mcd_rppg.py` | Multi-camera `C6_MCD_rPPG` 8-zone raw un-bandpassed RGB + `ppg_wave` extractor and Round 1 `OmniPhysNet v5.3` pulse-anchor exporter |
| `scripts/extract_all_datasets.py` | Multi-dataset extractor covering `C1_DLCN` (`779` clips), `Patial C1_PhysDrive` (`6` sessions), and `MPU-rPPG` (`3` `.mp4` sessions) with disk-space safety guard |
| `scripts/audit_other_datasets.py` | Aggregate-only dataset schema & SpO₂ column auditor |
| `scripts/run_round2_tests.py` | Full Round 2 verification suite (param cap, extended OOF metrics, risk–coverage, R/B sensitivity sweeps, 10–60 s pooling curve, paired C1/C4/C5/C7 stress tests, C2 D65 ITA fairness, latency/RTF) |
| `scripts/live_camera_demo.py` | Local browser-based live webcam test server (`http://127.0.0.1:8765`, YuNet 8-zone tracker + Round 1 HR + switchable Round 2 SpO₂ ensembles) |
| `models/` | **9 trained 5-fold × 3-seed ensembles** (`135` `.pt` checkpoints + aggregate `report.json` files, `~9.6 MB` total) |
| `results/round2_comprehensive_test_report.json` | Complete aggregate Round 2 test report (no row-level patient IDs) |

*Raw videos, `.npz` feature caches, pulse anchors, `labels*.csv`, and `oof_predictions.csv` are intentionally excluded via `.gitignore`.*

---

## Datasets Used (Local Aggregate Inventory)

| Source | Recordings | Unique Subjects | Sessions | SpO₂ Range | `< 95%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C6_MCD_rPPG`** (`mcd`) | `587` | `108` | `199` | `[86.0, 98.0, 99.0]` | `59` |
| **`C1_DLCN`** (`dlcn`) | `779` | `98` | `779` | `[87.5, 97.0, 99.0]` | `17` |
| **`Patial C1_PhysDrive`** (`physdrive`) | `6` | `1` | `6` | `[97.0, 97.5, 98.0]` | `0` |
| **`MPU-rPPG`** (`mpu`, `.mp4` subset) | `3` | `3` | `3` | `[97.0, 97.0, 97.0]` | `0` |

*`Sample_2` (`264` `.avi` clips) and `Contactless Sp02` (`1` `.mp4`) had no paired label files and were excluded.*

---

## Trained Models & Extended OOF Leaderboard (5 Folds × 3 Seeds = 15 Heads)

| Model (`models/<name>/`) | `n` (subj) | Anchor | Parts | MAE (med) | RMSE / ARMS | Bias | Bland–Altman 95% LoA | *r* | Skill (95% CI) | PR-only | Cov95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_full_mcddlcn_both`** | `1,366` (`206`) | `POS` | `both` | **`1.143`** (`1.102`) | **`1.713`** | `+0.400` | `[-2.865, +3.666]` | `+0.139` | `-0.037` (`[-0.070, -0.004]`) | `-0.051` | **`94.4%`** |
| **`v3_mcddlcn_pos_network`** | `782` (`206`) | `POS` | `network` | `1.227` (`1.185`) | `1.937` | `+0.361` | `[-3.373, +4.094]` | **`+0.176`** | `-0.035` (`[-0.064, -0.010]`) | `-0.122` | `92.3%` |
| `v3_mcddlcn_pos_both` | `782` (`206`) | `POS` | `both` | `1.229` (`1.185`) | `1.954` | `+0.408` | `[-3.339, +4.155]` | `+0.160` | `-0.037` (`[-0.065, -0.012]`) | `-0.122` | `92.3%` |
| `v3_all_pos_both` | `791` (`210`) | `POS` | `both` | `1.205` (`1.176`) | `1.933` | `+0.386` | `[-3.328, +4.100]` | `+0.169` | `-0.025` (`[-0.049, -0.005]`) | `-0.118` | `91.9%` |
| `v3_all_pos_ratios` | `791` (`210`) | `POS` | `ratios` | `1.206` (`1.176`) | `1.952` | `+0.451` | `[-3.275, +4.176]` | `+0.141` | `-0.025` (`[-0.042, -0.010]`) | `-0.118` | `91.8%` |
| **`v3_pos_both`** | `587` (`108`) | `POS` | `both` | `1.252` (`1.225`) | `2.056` | `+0.474` | `[-3.452, +4.399]` | `+0.169` | **`-0.022`** (`[-0.068, +0.017]`) | `-0.162` | `93.0%` |
| `v3_pos_ratios` | `587` (`108`) | `POS` | `ratios` | `1.262` (`1.225`) | `2.113` | `+0.592` | `[-3.388, +4.572]` | `+0.042` | `-0.031` (`[-0.058, -0.005]`) | `-0.162` | `90.6%` |
| `v3_omni_both` | `587` (`108`) | `Omni v5.3` | `both` | `1.256` (`1.225`) | `2.095` | `+0.581` | `[-3.367, +4.529]` | `+0.134` | `-0.025` (`[-0.075, +0.016]`) | `-0.164` | `91.8%` |
| `v3_omni_ratios` | `587` (`108`) | `Omni v5.3` | `ratios` | `1.264` (`1.225`) | `2.124` | `+0.600` | `[-3.396, +4.596]` | `-0.047` | `-0.032` (`[-0.059, -0.006]`) | `-0.164` | `90.5%` |

---

## Round 2 Verification Gates

| Gate | Result | Bar | Status |
| :--- | :--- | :--- | :---: |
| **Parameter budget** | `14,532`/head × `15` = **`217,980`** | `≤ 250,000` | **PASS** |
| **Efficiency / RTF** (`15` heads) | CPU **`54.67 ms` / 30s (`RTF = 0.00182`)** · CUDA `91.64 ms` (`RTF = 0.00305`, `10.89 MB` VRAM) | `RTF ≤ 0.5` | **PASS** |
| **Primary SpO₂ skill** | Best `v3_pos_both`: **`-0.022`** `[-0.068, +0.017]` · `v3_full_mcddlcn_both`: **`-0.037`** `[-0.070, -0.004]` | CI low `> 0.0` | **FAIL** |
| **Shortcut control** (`> PR-only`) | `v3_full`: `-0.037 > -0.051` · `v3_pos_both`: `-0.022 > -0.162` | `> PR-only` | **PASS** |
| **R-pulse `+20%` sensitivity probe** | `v3_full`: **`+0.025`** (`MEAN_COLLAPSE`) · `network`: **`+0.061`** · `pos_both`: **`+0.090`** (`WRONG_SIGN`) | Clearly negative | **FAIL** |
| **Paired constraints** (`C1/C4/C5/C7`, emulated trace-level) | Max added error **`+0.006`** (`CI upper ≤ +0.027`) | CI upper `< 0.2` | **PASS*** |
| **Fairness (`C2`, float64 D65 `ITA°`)** | Powered `Δ_Fitz = 0.784` (`I`: `1.547`, `III`: `1.828` outside `±25%` bar; `II/IV/V/VI` pass) | `±25%` of pooled | **PARTIAL** |
| **ARMS context** *(ISO 80601-2-61, NOT certification)* | `v3_full`: **`1.713%`** | `≤ 3.0%` context | **PASS** |

*\*Near-zero added error under trace-level degradations reflects both robustness and predictions anchored closely to the source median.*

---

## Quick Usage

```bash
pip install -r requirements.txt

# 1. Synthetic sanity check (verifies pipeline & confirms <= 0 skill when no signal exists)
python train_spo2_v3.py --selftest

# 2. Train on your own local labels.csv (file, subject, session, source, spo2, condition, anchor)
python train_spo2_v3.py --labels path/to/labels.csv --out runs/v3 --parts both --steps 600 --windows 3 --seeds 3

# 3. Evaluate a frozen run on unseen subjects
python train_spo2_v3.py --labels path/to/unseen.csv --apply models/v3_full_mcddlcn_both

# 4. Run full Round 2 diagnostic suite (requires local extracted cache_npz/ + SPC-RRU)
python scripts/run_round2_tests.py

# 5. Launch live webcam prototype (http://127.0.0.1:8765)
python scripts/live_camera_demo.py
```

## Key Finding

In layman's terms: **the engineering pipeline is fast, tiny, and verified, but SpO₂ accuracy is not yet better than predicting a typical healthy baseline (~97–98%)** on compressed consumer-RGB video (`MAE = 1.143%` vs. median `1.102%`, `r = +0.139` to `+0.176`). Further gains require higher-SNR, broader-dynamic-range oxygen recordings (or NIR/raw uncompressed video).
