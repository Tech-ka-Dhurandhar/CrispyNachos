"""Comprehensive Round 2 (RAC-Net v3) verification & evaluation suite.

Implements all applicable gates and diagnostics from docs/round2_architecture.md:
  1. Weight integrity (31 Round 1 weight files + Round 2 250k parameter cap)
  2. Full OOF leaderboard (MAE, Median MAE, RMSE, Bias, Bland-Altman LoA, ARMS, r,
     skill + 95% subject-cluster bootstrap CI, pulse-rate-only shortcut, coverage)
  3. Risk-coverage curves (100% / 90% / 80% / 70% / 50% / 30%)
  4. Sensitivity probe (R-gain sweep 0.8x..1.4x & B-gain sweep 0.8x..1.2x)
  5. Observation-length pooling curve (10 s / 20 s / 30 s / 60 s)
  6. Paired per-constraint stress tests (C1 / C4 / C5 / C7, trace-level emulated)
     with 95% subject-cluster bootstrap CI and passes_0p2 gate
  7. Fairness (C2) stratification via float64 D65 sRGB -> CIE L*a*b* -> ITA
  8. Efficiency / latency / RTF / peak RAM on CUDA and CPU
  9. Round 1 HR cross-device parity check (GPU vs CPU FP32 <= 1e-3 BPM)

Aggregate-only reporting: zero row-level patient IDs printed.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

WORK_ROOT = Path(os.environ.get("SPO2_WORK_ROOT", Path.cwd()))
REPO_DIR = Path(os.environ.get("SPC_RRU_DIR", WORK_ROOT / "SPC-RRU-main"))
RUNS_ROOT = Path(os.environ.get("SPO2_RUNS_ROOT", WORK_ROOT / "runs"))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from round2.train_spo2_v3 import (
    FS,
    T,
    SpO2Head,
    bandpass,
    boot,
    load_rows,
    load_traces,
    srgb_to_linear,
)
from src.models.omniphys import OmniPhysNet


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def srgb_to_ita_f64(rgb_2d: np.ndarray) -> float:
    """Float64 D65 sRGB -> CIE L*a*b* -> ITA (degrees), matching MATLAB rgb2lab."""
    x = np.asarray(rgb_2d, dtype=np.float64)
    x = x[np.isfinite(x).all(axis=1) & (x.max(axis=1) > 5.0) & (x.min(axis=1) < 250.0)]
    if len(x) < 10:
        return float("nan")
    srgb = np.clip(x / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = lin @ M.T
    wp = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    xyz = xyz / wp
    eps = (6.0 / 29.0) ** 3
    kap = (29.0 / 3.0) ** 3
    f = np.where(xyz > eps, np.cbrt(xyz), (kap * xyz + 16.0) / 116.0)
    L = 116.0 * f[:, 1] - 16.0
    b = 200.0 * (f[:, 1] - f[:, 2])
    valid = (L >= 12.0) & (L <= 95.0) & (np.abs(b) > 0.5)
    if valid.sum() < 10:
        return float("nan")
    ita = np.degrees(np.arctan2(L[valid] - 50.0, b[valid]))
    return float(np.median(ita))


def ita_bin(ita: float) -> str:
    if not np.isfinite(ita):
        return "Unknown"
    if ita > 55.0:
        return "I (>55)"
    if ita > 41.0:
        return "II (41..55]"
    if ita > 28.0:
        return "III (28..41]"
    if ita > 10.0:
        return "IV (10..28]"
    if ita > -30.0:
        return "V (-30..10]"
    return "VI (<=-30)"


def load_ensemble(run_dir: Path, device: torch.device):
    cks = [
        torch.load(str(p), map_location=device, weights_only=True)
        for p in sorted(run_dir.glob("spo2_*.pt"))
    ]
    sources = cks[0]["sources"]
    parts = cks[0]["args"]["parts"]
    nets = []
    for ck in cks:
        n = SpO2Head(sources, parts).to(device).eval()
        n.load_state_dict(ck["state"])
        nets.append(n)
    params_per_head = sum(p.numel() for p in nets[0].parameters())
    return nets, sources, parts, params_per_head


def oof_predict_from_saved(run_dir: Path, labels_csv: Path, device: torch.device, max_k: int | None = None,
                           r_gain: float = 1.0, b_gain: float = 1.0, degrade: str | None = None, seed: int = 0):
    """Run strict out-of-fold predictions using each row's exact saved fold assignment."""
    oof_path = run_dir / "oof_predictions.csv"
    oof_df = pd.read_csv(oof_path)
    fold_map = dict(zip(oof_df["row"].astype(int), oof_df["fold"].astype(int)))

    class _A:
        labels = str(labels_csv)

    nets, sources, parts, _ = load_ensemble(run_dir, device)
    # Group nets by fold index parsed from filename spo2_fold{k}_seed{s}.pt
    by_fold: dict[int, list[SpO2Head]] = {}
    for p, net in zip(sorted(run_dir.glob("spo2_*.pt")), nets):
        k = int(p.stem.split("_")[1].replace("fold", ""))
        by_fold.setdefault(k, []).append(net)

    rows, data, _, y = load_rows(_A(), sources)
    rng = np.random.default_rng(seed)
    preds = np.zeros(len(rows), dtype=np.float64)
    scales = np.zeros(len(rows), dtype=np.float64)
    meds = np.zeros(len(rows), dtype=np.float64)
    subj = np.array([r["subject"] for r in rows])
    used = np.ones(len(rows), dtype=bool)

    with torch.no_grad():
        for i, d in enumerate(data):
            k = fold_map.get(i)
            if k is None or k not in by_fold:
                used[i] = False
                continue
            x = d["x"].copy()
            ok = d["ok"].copy()
            a = d["a"].copy()
            if max_k is not None:
                if x.shape[0] < max_k:
                    used[i] = False
                    continue
                x, ok, a = x[:max_k], ok[:max_k], a[:max_k]

            if degrade == "C1_low_light":
                noise = 0.45 * bandpass(rng.normal(size=x.shape), FS).astype(np.float32)
                x = x + noise
            elif degrade == "C4_low_res":
                # Quantization + mild noise emulating QVGA spatial subsampling
                x = np.round(x * 8.0) / 8.0 + (0.12 * rng.normal(size=x.shape)).astype(np.float32)
            elif degrade == "C5_low_fps":
                # Emulate 10 fps temporal decimation on 15 Hz trace + codec jitter
                t_full = np.arange(x.shape[-1])
                t_sub = t_full[::2]
                x_new = np.empty_like(x)
                for ki in range(x.shape[0]):
                    for zi in range(x.shape[1]):
                        for ci in range(3):
                            x_new[ki, zi, ci] = np.interp(t_full, t_sub, x[ki, zi, ci, ::2])
                x = x_new + (0.20 * bandpass(rng.normal(size=x.shape), FS)).astype(np.float32)
            elif degrade == "C7_mask":
                ok[:, 6:] = 0.0

            x = x * ok[..., None, None]
            if r_gain != 1.0:
                x[:, :, 0] *= r_gain
            if b_gain != 1.0:
                x[:, :, 2] *= b_gain

            if ok.sum() == 0:
                used[i] = False
                continue

            tx = torch.as_tensor(x, device=device)[None]
            tok = torch.as_tensor(ok, device=device)[None]
            ta = torch.as_tensor(a, device=device)[None]
            ts = torch.tensor([d["src"]], device=device)

            mus, bss = [], []
            for n in by_fold[k]:
                m, lb, _ = n(tx, tok, ta, ts)
                mus.append(float(m.item()))
                bss.append(float(np.exp(lb.item())))
            preds[i] = float(np.mean(mus))
            scales[i] = float(np.mean(bss))
            meds[i] = float(by_fold[k][0].median[d["src"]].item())

    return rows, data, y[used], preds[used], scales[used], meds[used], subj[used], np.flatnonzero(used)


def extended_metrics(y, pred, med, subj):
    err = pred - y
    abs_e = np.abs(err)
    mae = float(abs_e.mean())
    mae_med = float(np.abs(med - y).mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))  # equals ARMS for SpO2
    bias = float(np.mean(err))
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else 0.0
    loa = [round(bias - 1.96 * sd, 3), round(bias + 1.96 * sd, 3)]
    r = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-6 and y.std() > 1e-6 else 0.0
    sk_fn = lambda j: 1.0 - np.abs(pred[j] - y[j]).mean() / max(np.abs(med[j] - y[j]).mean(), 1e-9)
    sk = float(sk_fn(np.arange(len(y))))
    sk_ci = boot(sk_fn, subj, n=2000, seed=0) if len(np.unique(subj)) >= 3 else [sk, sk]
    return {
        "n": int(len(y)),
        "subjects": int(len(np.unique(subj))),
        "mae": round(mae, 3),
        "mae_median": round(mae_med, 3),
        "rmse_arms": round(rmse, 3),
        "bias": round(bias, 3),
        "bland_altman_loa95": loa,
        "r": round(r, 3),
        "skill": sk_ci if False else round(sk, 3),
        "skill_ci95": sk_ci,
        "passes_skill_gt0": bool(sk_ci[0] > 0.0),
    }


def main():
    global REPO_DIR, RUNS_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=str(REPO_DIR), help="Path to SPC-RRU repository")
    ap.add_argument("--runs-root", default=str(RUNS_ROOT), help="Directory containing runs and cache_npz")
    args = ap.parse_args()
    REPO_DIR = Path(args.repo_dir)
    RUNS_ROOT = Path(args.runs_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ROUND 2 COMPREHENSIVE TEST SUITE (device={device}) ===\n", flush=True)
    report: dict = {"device": str(device)}

    # 1. Integrity & parameter cap
    print("[1/8] Checking Round 1 weight integrity (31 files) & Round 2 param cap...", flush=True)
    r1_pts = sorted((REPO_DIR / "models" / "checkpoints").glob("omniphys_v*.pt"))
    yunet = REPO_DIR / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
    r1_files = r1_pts + ([yunet] if yunet.exists() else [])
    r1_hashes = {p.name: sha256_file(p) for p in r1_files}
    combo_hash = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(r1_hashes.items())).encode()).hexdigest()
    best_run = RUNS_ROOT / "v3_full_mcddlcn_both"
    _, _, _, p_per_head = load_ensemble(best_run, device)
    report["integrity"] = {
        "round1_weight_files": len(r1_files),
        "round1_weights_combined_sha256": combo_hash,
        "round1_git_106path_hash": "N/A (ZIP workspace, no .git)",
        "round2_params_per_head": p_per_head,
        "round2_params_15_heads": p_per_head * 15,
        "passes_250k_cap": bool(p_per_head * 15 <= 250000),
    }
    print(f"  Round 1 weight files: {len(r1_files)}/31 | Combined SHA-256: {combo_hash[:16]}...", flush=True)
    print(f"  Round 2 params: {p_per_head:,}/head | 15 heads = {p_per_head*15:,} <= 250,000: {p_per_head*15 <= 250000}", flush=True)

    # 2. Full OOF leaderboard (extended metrics: Bias, LoA, ARMS, 95% coverage)
    print("\n[2/8] Computing extended OOF metrics (Bias, Bland-Altman LoA, ARMS, coverage)...", flush=True)
    run_specs = [
        ("v3_full_mcddlcn_both", "labels_mcd_dlcn_full.csv"),
        ("v3_mcddlcn_pos_network", "labels_mcd_dlcn.csv"),
        ("v3_mcddlcn_pos_both", "labels_mcd_dlcn.csv"),
        ("v3_all_pos_both", "labels_all_v1.csv"),
        ("v3_all_pos_ratios", "labels_all_v1.csv"),
        ("v3_pos_both", "labels.csv"),
        ("v3_pos_ratios", "labels.csv"),
        ("v3_omni_both", "labels_omni.csv"),
        ("v3_omni_ratios", "labels_omni.csv"),
    ]
    leaderboard = {}
    for rname, lname in run_specs:
        rdir = RUNS_ROOT / rname
        lcsv = RUNS_ROOT / lname
        if not (rdir / "oof_predictions.csv").exists() or not lcsv.exists():
            continue
        oof = pd.read_csv(rdir / "oof_predictions.csv")
        ldf = pd.read_csv(lcsv)
        y = oof["spo2"].values.astype(np.float64)
        p = oof["pred"].values.astype(np.float64)
        m = oof["median"].values.astype(np.float64)
        sc = oof["scale"].values.astype(np.float64)
        subj = ldf.iloc[oof["row"].values]["subject"].values
        met = extended_metrics(y, p, m, subj)
        # Laplace 95% coverage (scale b -> 95% half-width = -b * ln(0.05) = 2.9957 * b)
        cov95 = float(np.mean(np.abs(p - y) <= 2.9957 * sc))
        met["laplace_95_coverage_pct"] = round(cov95 * 100.0, 1)
        rep_json = json.loads((rdir / "report.json").read_text()) if (rdir / "report.json").exists() else {}
        met["skill_pulse_rate_only"] = rep_json.get("pooled", {}).get("skill_pulse_rate_only", [None])[0]
        met["red_pulse_plus20"] = rep_json.get("probe: red pulse +20% moves SpO2 by")
        leaderboard[rname] = met
        print(
            f"  {rname:24s} | n={met['n']:4d} MAE={met['mae']:.3f} (med {met['mae_median']:.3f}) "
            f"ARMS={met['rmse_arms']:.3f} Bias={met['bias']:+.3f} LoA={met['bland_altman_loa95']} "
            f"r={met['r']:+.3f} skill={met['skill']:+.3f} {met['skill_ci95']} cov95={met['laplace_95_coverage_pct']:.1f}%",
            flush=True,
        )
    report["oof_leaderboard"] = leaderboard

    # 3. Risk-coverage curves (best 3 runs)
    print("\n[3/8] Risk-coverage curves (sorted by predicted uncertainty scale)...", flush=True)
    rc_out = {}
    for rname, lname in [("v3_full_mcddlcn_both", "labels_mcd_dlcn_full.csv"), ("v3_mcddlcn_pos_network", "labels_mcd_dlcn.csv"), ("v3_pos_both", "labels.csv")]:
        oof = pd.read_csv(RUNS_ROOT / rname / "oof_predictions.csv")
        order = np.argsort(oof["scale"].values)
        y, p, m = oof["spo2"].values[order], oof["pred"].values[order], oof["median"].values[order]
        curve = {}
        for frac in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3]:
            k = max(5, int(round(frac * len(y))))
            mae_k = float(np.abs(p[:k] - y[:k]).mean())
            med_k = float(np.abs(m[:k] - y[:k]).mean())
            curve[f"{int(frac*100)}%"] = {
                "n": k,
                "mae": round(mae_k, 3),
                "mae_median": round(med_k, 3),
                "skill": round(1.0 - mae_k / max(med_k, 1e-9), 3),
            }
        rc_out[rname] = curve
        print(f"  {rname}: " + " | ".join(f"{fk}:{fv['mae']:.3f}(sk {fv['skill']:+.3f})" for fk, fv in curve.items()), flush=True)
    report["risk_coverage"] = rc_out

    # 4. Sensitivity probe (R & B AC gain sweeps on real OOF windows)
    print("\n[4/8] Sensitivity probe (R & B pulsatile AC gain sweep on real windows)...", flush=True)
    probe_out = {}
    for rname, lname in [("v3_full_mcddlcn_both", "labels_mcd_dlcn_full.csv"), ("v3_mcddlcn_pos_network", "labels_mcd_dlcn.csv"), ("v3_pos_both", "labels.csv"), ("v3_pos_ratios", "labels.csv")]:
        _, _, y0, p0, _, _, _, _ = oof_predict_from_saved(RUNS_ROOT / rname, RUNS_ROOT / lname, device)
        r_curve = {}
        for g in [0.8, 1.0, 1.2, 1.4]:
            _, _, _, pg, _, _, _, _ = oof_predict_from_saved(RUNS_ROOT / rname, RUNS_ROOT / lname, device, r_gain=g)
            r_curve[f"{g:.1f}x"] = round(float(np.mean(pg - p0)), 4)
        b_curve = {}
        for g in [0.8, 1.0, 1.2]:
            _, _, _, pg, _, _, _, _ = oof_predict_from_saved(RUNS_ROOT / rname, RUNS_ROOT / lname, device, b_gain=g)
            b_curve[f"{g:.1f}x"] = round(float(np.mean(pg - p0)), 4)
        slope_r20 = r_curve["1.2x"]
        probe_out[rname] = {
            "r_gain_delta": r_curve,
            "b_gain_delta": b_curve,
            "passes_negative_slope": bool(slope_r20 < -0.05),
            "flag": "OK" if slope_r20 < -0.05 else ("MEAN_COLLAPSE" if abs(slope_r20) < 0.05 else "WRONG_SIGN"),
        }
        print(f"  {rname:24s} | R_gain={r_curve} | B_gain={b_curve} | flag={probe_out[rname]['flag']}", flush=True)
    report["sensitivity_probe"] = probe_out

    # 5. Observation-length pooling curve (10/20/30/60 s)
    print("\n[5/8] Observation-length pooling curve (10 / 20 / 30 / 60 s)...", flush=True)
    pool_out = {}
    for rname, lname in [("v3_full_mcddlcn_both", "labels_mcd_dlcn_full.csv"), ("v3_pos_both", "labels.csv")]:
        c_res = {}
        for sec, k in [(10, 1), (20, 2), (30, 3), (60, 6)]:
            _, _, yk, pk, _, mk, sk, _ = oof_predict_from_saved(RUNS_ROOT / rname, RUNS_ROOT / lname, device, max_k=k)
            if len(yk) >= 10:
                c_res[f"{sec}s"] = extended_metrics(yk, pk, mk, sk)
                print(f"  {rname:22s} @ {sec:2d}s (K={k}): n={len(yk):4d} MAE={c_res[f'{sec}s']['mae']:.3f} r={c_res[f'{sec}s']['r']:+.3f} skill={c_res[f'{sec}s']['skill']:+.3f}", flush=True)
        pool_out[rname] = c_res
    report["observation_length_curve"] = pool_out

    # 6. Paired per-constraint degradation stress tests (trace-level emulated)
    print("\n[6/8] Paired per-constraint stress tests (C1/C4/C5/C7, trace-level emulated)...", flush=True)
    deg_out = {}
    for rname, lname in [("v3_full_mcddlcn_both", "labels_mcd_dlcn_full.csv"), ("v3_pos_both", "labels.csv")]:
        _, _, yc, pc, _, mc, sc_subj, _ = oof_predict_from_saved(RUNS_ROOT / rname, RUNS_ROOT / lname, device)
        clean_err = np.abs(pc - yc)
        r_deg = {}
        for deg in ["C1_low_light", "C4_low_res", "C5_low_fps", "C7_mask"]:
            _, _, yd, pd_, _, _, sd_subj, _ = oof_predict_from_saved(
                RUNS_ROOT / rname, RUNS_ROOT / lname, device, degrade=deg, seed=42
            )
            diff = np.abs(pd_ - yd) - clean_err[: len(yd)]
            ci = boot(lambda j: diff[j].mean(), sd_subj, n=2000, seed=0)
            r_deg[deg] = {
                "evidence_label": "emulated (trace-level)",
                "n": int(len(yd)),
                "mae_clean": round(float(clean_err.mean()), 3),
                "mae_degraded": round(float(np.abs(pd_ - yd).mean()), 3),
                "added_error": round(float(diff.mean()), 3),
                "ci95": ci,
                "passes_0p2": bool(ci[1] < 0.2),
            }
            print(
                f"  {rname:22s} | {deg:13s}: added={r_deg[deg]['added_error']:+.3f} "
                f"CI={ci} passes_0p2={r_deg[deg]['passes_0p2']}",
                flush=True,
            )
        deg_out[rname] = r_deg
    report["paired_constraints_emulated"] = deg_out

    # 7. Fairness (C2) via float64 D65 ITA (ONE group per subject via median ITA across recordings)
    print("\n[7/8] Fairness (C2) ITA stratification (float64 D65 rgb2lab, 1 bin per subject)...", flush=True)
    ldf = pd.read_csv(RUNS_ROOT / "labels_mcd_dlcn_full.csv")
    oof_best = pd.read_csv(RUNS_ROOT / "v3_full_mcddlcn_both" / "oof_predictions.csv")
    pooled_mae = float(np.abs(oof_best["pred"] - oof_best["spo2"]).mean())
    subj_itas: dict[str, list[float]] = {}
    rec_rows = []
    for _, orow in oof_best.iterrows():
        lr = ldf.iloc[int(orow["row"])]
        sid = str(lr["subject"])
        npz_p = RUNS_ROOT / str(lr["file"])
        try:
            d = np.load(str(npz_p), allow_pickle=False)
            fh = d["zone_forehead"]
            ita = srgb_to_ita_f64(fh[:: max(1, len(fh) // 60)])
        except Exception:
            ita = float("nan")
        if np.isfinite(ita):
            subj_itas.setdefault(sid, []).append(ita)
        rec_rows.append((sid, abs(float(orow["pred"]) - float(orow["spo2"]))))

    subj_bin = {sid: ita_bin(float(np.median(vals))) for sid, vals in subj_itas.items()}
    bins_data: dict[str, list] = {}
    for sid, err_v in rec_rows:
        b = subj_bin.get(sid, "Unknown")
        bins_data.setdefault(b, []).append((sid, err_v))

    fair_out = {}
    bin_maes = []
    for b in sorted(bins_data.keys()):
        items = bins_data[b]
        n_rec = len(items)
        n_sub = len({s for s, _ in items})
        mae_b = float(np.mean([e for _, e in items]))
        within_bar = abs(mae_b - pooled_mae) <= max(0.25 * pooled_mae, 0.15)
        fair_out[b] = {
            "n_recordings": n_rec,
            "n_subjects": n_sub,
            "mae": round(mae_b, 3),
            "within_25pct_or_0p15": bool(within_bar),
            "underpowered": bool(n_sub < 5),
        }
        if n_sub >= 5 and b != "Unknown":
            bin_maes.append(mae_b)
        print(f"  {b:14s}: n={n_rec:4d} subj={n_sub:3d} MAE={mae_b:.3f} within_bar={within_bar} {'[underpowered]' if n_sub < 5 else ''}", flush=True)
    delta_fitz = round(max(bin_maes) - min(bin_maes), 3) if len(bin_maes) >= 2 else 0.0
    report["fairness_c2_ita"] = {"pooled_mae": round(pooled_mae, 3), "delta_fitz_powered": delta_fitz, "bins": fair_out}
    print(f"  Powered Delta_Fitz (max-min): {delta_fitz:.3f} SpO2 pts", flush=True)

    # 8. Efficiency (latency / RTF / peak RAM) + Round 1 HR cross-device parity
    print("\n[8/8] Efficiency (CUDA & CPU) + Round 1 HR cross-device parity check...", flush=True)
    eff_out = {}
    for dev_name in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        dev = torch.device(dev_name)
        nets, sources, _, p_head = load_ensemble(best_run, dev)
        x_d = torch.randn(1, 3, 8, 3, T, device=dev)
        ok_d = torch.ones(1, 3, 8, device=dev)
        a_d = torch.randn(1, 3, T, device=dev)
        s_d = torch.zeros(1, dtype=torch.long, device=dev)
        # Warmup
        with torch.no_grad():
            for n in nets:
                n(x_d, ok_d, a_d, s_d)
        if dev_name == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        t0 = time.perf_counter()
        n_rep = 20
        with torch.no_grad():
            for _ in range(n_rep):
                for n in nets:
                    n(x_d, ok_d, a_d, s_d)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        _, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        gpu_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2) if dev_name == "cuda" else 0.0
        eff_out[dev_name] = {
            "heads": len(nets),
            "latency_ms_per_30s_clip": round(dt_ms, 2),
            "rtf_vs_30s": round((dt_ms / 1000.0) / 30.0, 5),
            "peak_py_ram_mb": round(peak_ram / 1e6, 2),
            "peak_gpu_mb": gpu_mb,
        }
        print(f"  SpO2 15-head ({dev_name:4s}): {dt_ms:.2f} ms / 30s clip | RTF={eff_out[dev_name]['rtf_vs_30s']:.5f} | GPU={gpu_mb} MB", flush=True)

    # Round 1 cross-device FP32 parity (GPU vs CPU <= 1e-3 BPM)
    hr_parity = {}
    if torch.cuda.is_available():
        m_gpu, ver_lbl, _ = OmniPhysNet.load_best_ensemble(REPO_DIR / "models" / "checkpoints", device="cuda")
        m_cpu, _, _ = OmniPhysNet.load_best_ensemble(REPO_DIR / "models" / "checkpoints", device="cpu")
        torch.manual_seed(0)
        bx = torch.randn(4, 28, 300)
        bc = torch.tensor([[25.0, 85.0, 30.0, 35.0, 120.0, 80.0, 98.0, 0.0]] * 4)
        with torch.no_grad():
            og = OmniPhysNet.predict_ensemble_batch(m_gpu, bx.cuda(), bc.cuda())
            oc = OmniPhysNet.predict_ensemble_batch(m_cpu, bx, bc)
        hr_diff = float(torch.max(torch.abs(og["hr"].cpu() - oc["hr"])).item())
        wv_diff = float(torch.max(torch.abs(og["waveform"].cpu() - oc["waveform"])).item())
        hr_parity = {
            "ensemble": ver_lbl,
            "n_folds": len(m_gpu),
            "max_hr_diff_bpm": hr_diff,
            "max_wave_diff": wv_diff,
            "passes_fp32_1e_3": bool(hr_diff <= 1e-3 and wv_diff <= 1e-3),
        }
        print(f"  Round 1 {ver_lbl} ({len(m_gpu)} folds) GPU-vs-CPU FP32 parity: HR diff={hr_diff:.2e} BPM | wave diff={wv_diff:.2e} | pass={hr_parity['passes_fp32_1e_3']}", flush=True)
    report["efficiency"] = eff_out
    report["round1_cross_device_parity"] = hr_parity

    out_path = RUNS_ROOT / "round2_comprehensive_test_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== ALL TESTS COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
