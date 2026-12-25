"""Direct-from-Drive Round 2 SpO2 (RAC-Net v3) extraction, anchor generation, and training."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

WORK_ROOT = Path(os.environ.get("SPO2_WORK_ROOT", Path.cwd()))
REPO_DIR = Path(os.environ.get("SPC_RRU_DIR", WORK_ROOT / "SPC-RRU-main"))
DATA_ROOT = Path(os.environ.get("SPO2_DATA_ROOT", WORK_ROOT / "datasets"))
OUT_ROOT = Path(os.environ.get("SPO2_OUT_ROOT", WORK_ROOT / "runs"))
CACHE_DIR = OUT_ROOT / "cache_npz"
ANCHOR_DIR = OUT_ROOT / "anchors"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.preprocessing.face_tracker import FacialROITracker

YUNET_PATH = REPO_DIR / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
ZONE_KEYS = [
    "zone_forehead",
    "zone_left_forehead",
    "zone_glabella",
    "zone_right_forehead",
    "zone_left_periocular",
    "zone_right_periocular",
    "zone_left_cheek",
    "zone_right_cheek",
]
TRACKER_NAMES = [k.replace("zone_", "") for k in ZONE_KEYS]


def parse_true_fps(meta_path: Path, fallback_fps: float = 30.0) -> float:
    if not meta_path.exists():
        return fallback_fps
    try:
        lines = [ln.strip() for ln in meta_path.read_text(errors="ignore").splitlines() if ln.strip()]
        if len(lines) >= 20:
            t0 = datetime.fromisoformat(lines[0].split(None, 1)[1])
            t1 = datetime.fromisoformat(lines[-1].split(None, 1)[1])
            dur = (t1 - t0).total_seconds()
            if dur > 5.0:
                return float((len(lines) - 1) / dur)
    except Exception:
        pass
    return fallback_fps


def clean_spo2(val) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v) or v < 70.0 or v > 100.0 or v == 127.0:
        return ""
    return f"{v:.2f}"


def extract_one_mcd(row_dict: dict, mcd_dir: Path, max_frames: int) -> dict | None:
    pid = int(row_dict["patient_id"])
    cam = str(row_dict["camera"]).strip()
    view = str(row_dict["view"]).strip()
    vid_rel = str(row_dict["video"]).strip()
    meta_rel = str(row_dict["meta"]).strip()
    state = "after" if "after" in vid_rel else "before"
    spo2_str = clean_spo2(row_dict.get("saturation"))
    if not spo2_str:
        return None

    fname = f"mcd_{pid}_{cam}_{state}.npz"
    out_npz = CACHE_DIR / fname

    def _row():
        return {
            "file": f"cache_npz/{fname}",
            "subject": f"mcd_{pid}",
            "session": f"mcd_{pid}_{state}",
            "source": "mcd",
            "spo2": spo2_str,
            "condition": "clean",
            "anchor": "",
        }

    # Resume support: skip extraction if valid cache already exists
    if out_npz.exists() and out_npz.stat().st_size > 2048:
        return _row()

    vid_path = mcd_dir / vid_rel
    meta_path = mcd_dir / meta_rel
    npy_path = mcd_dir / "ppg_sync_npy" / f"mcd__{pid}__{state}_{view}.npy"
    if not vid_path.exists():
        return None

    try:
        ppg_sync = np.load(str(npy_path)).astype(np.float32) if npy_path.exists() else None
        fps_true = parse_true_fps(meta_path, fallback_fps=30.0)

        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            return None

        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (5.0 <= vid_fps <= 240.0):
            vid_fps = 30.0
        fps_use = fps_true if (5.0 <= fps_true <= 240.0) else vid_fps

        tracker = FacialROITracker(
            detect_interval=20,
            yunet_model_path=str(YUNET_PATH) if YUNET_PATH.exists() else None,
        )
        traces = {k: [] for k in ZONE_KEYS}
        confs = []
        limit = min(max_frames, len(ppg_sync)) if ppg_sync is not None else max_frames

        idx = 0
        while idx < limit:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = tracker.track_and_extract(rgb)
            confs.append(float(res["confidence"]))
            for zk, tk in zip(ZONE_KEYS, TRACKER_NAMES):
                traces[zk].append(res["mean_rgb"][tk])
            idx += 1
        cap.release()

        n = len(traces["zone_forehead"])
        mean_conf = float(np.mean(confs)) if confs else 0.0
        # round2/train_spo2_v3.py requires >= 10s window at 15 Hz
        if n < max(300, int(round(10.5 * fps_use))) or mean_conf < 0.45:
            return None

        save_dict = {k: np.array(v, dtype=np.float32) for k, v in traces.items()}
        save_dict["fps"] = np.float32(fps_use)
        save_dict["n_frames"] = np.int32(n)
        save_dict["locked_fraction"] = np.float32(mean_conf)
        if ppg_sync is not None and len(ppg_sync) >= n:
            pw = ppg_sync[:n]
            if np.isfinite(pw).all() and float(np.std(pw)) > 1e-4:
                save_dict["ppg_wave"] = pw

        tmp_path = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(str(tmp_path), **save_dict)
        os.replace(tmp_path, out_npz)
        return _row()
    except Exception:
        return None


def write_labels_csv(rows: list[dict], labels_csv: Path) -> None:
    tmp = labels_csv.with_suffix(".tmp.csv")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "subject", "session", "source", "spo2", "condition", "anchor"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["file"]))
    os.replace(tmp, labels_csv)


def cmd_extract(args) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mcd_dir = DATA_ROOT / "C6_MCD_rPPG"
    db = pd.read_csv(mcd_dir / "db.csv")

    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()]
    sub = db[db["camera"].isin(cameras)].copy()
    sub["spo2_num"] = pd.to_numeric(sub["saturation"], errors="coerce")
    sub = sub[(sub["spo2_num"] >= 70.0) & (sub["spo2_num"] <= 100.0) & (sub["spo2_num"] != 127.0)].copy()

    # Smart ordering: hypoxemic (<95%) first, then smaller cameras (IriunWebcam/USBVideo) for fast diversity
    cam_rank = {"IriunWebcam": 0, "USBVideo": 1, "FullHDwebcam": 2}
    sub["is_hypox"] = (sub["spo2_num"] < 95.0).astype(int)
    sub["cam_rank"] = sub["camera"].map(lambda c: cam_rank.get(c, 3))
    sub["has_cached"] = sub.apply(
        lambda r: int(
            (CACHE_DIR / f"mcd_{int(r['patient_id'])}_{str(r['camera']).strip()}_{'after' if 'after' in str(r['video']) else 'before'}.npz").exists()
        ),
        axis=1,
    )
    sub = sub.sort_values(
        by=["has_cached", "is_hypox", "patient_id", "step", "cam_rank"],
        ascending=[False, False, True, True, True],
    ).reset_index(drop=True)

    if args.max_videos is not None:
        sub = sub.head(args.max_videos)

    labels_csv = OUT_ROOT / "labels.csv"
    rows = []
    rec_list = sub.to_dict(orient="records")
    already = sum(int(r["has_cached"]) for r in rec_list)
    print(
        f"[EXTRACT] Queue={len(rec_list)} videos ({int(sub['patient_id'].nunique())} subjects) | "
        f"already_cached={already} | workers={args.workers} | max_frames={args.max_frames}",
        flush=True,
    )

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(extract_one_mcd, rd, mcd_dir, args.max_frames) for rd in rec_list]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                rows.append(res)
            if done % 25 == 0 or done == len(rec_list):
                write_labels_csv(rows, labels_csv)
                n_subj = len({r["subject"] for r in rows})
                n_sess = len({r["session"] for r in rows})
                rate = done / max(1e-6, (time.time() - t0) / 60.0)
                print(
                    f"  [{done}/{len(rec_list)}] usable={len(rows)} sess={n_sess} subj={n_subj} "
                    f"| rate={rate:.1f} vid/min | elapsed={(time.time()-t0)/60:.1f} min",
                    flush=True,
                )

    write_labels_csv(rows, labels_csv)
    print(f"[EXTRACT DONE] Total usable={len(rows)} | saved {labels_csv}", flush=True)


def cmd_anchors(args) -> None:
    """Export Round 1 OmniPhysNet v5.3 pulse-waveform anchors (GPU) into <out-root>/anchors/."""
    import torch
    from scripts.train_clinical_omniphys import (
        CANONICAL_FS,
        CANONICAL_WINDOW,
        bandpass_zero_phase,
        resample_1d_or_2d,
    )
    from src.classical.rppg_pos import POSAlgorithm
    from src.models.omniphys import OmniPhysNet

    ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
    labels_csv = OUT_ROOT / "labels.csv"
    with open(labels_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, ver_label, _ = OmniPhysNet.load_best_ensemble(REPO_DIR / "models" / "checkpoints", device=device)
    print(f"[ANCHORS] Loaded Round 1 {ver_label} ({len(models)} folds) on {device} | rows={len(rows)}", flush=True)

    zone_order = (
        "forehead", "left_forehead", "glabella", "right_forehead",
        "left_periocular", "right_periocular", "left_cheek",
    )
    pos_alg = POSAlgorithm(fps=CANONICAL_FS, win_sec=1.6)
    stride = CANONICAL_WINDOW // 2
    out_rows = []
    t0 = time.time()

    for i, r in enumerate(rows, 1):
        npz_path = OUT_ROOT / r["file"]
        stem = Path(r["file"]).stem
        anc_rel = f"anchors/{stem}.npy"
        anc_path = OUT_ROOT / anc_rel
        rc = dict(r)

        if anc_path.exists() and anc_path.stat().st_size > 256:
            rc["anchor"] = anc_rel
            out_rows.append(rc)
            continue

        try:
            d = np.load(str(npz_path), allow_pickle=False)
            fps = float(d["fps"])
            n_orig = int(d["zone_forehead"].shape[0])
            sample30 = resample_1d_or_2d(d["zone_forehead"], src_fps=fps, dst_fps=CANONICAL_FS)
            n30 = sample30.shape[0]
            if n30 < CANONICAL_WINDOW:
                out_rows.append(rc)
                continue

            c28 = np.zeros((28, n30), dtype=np.float32)
            for z_idx, z_name in enumerate(zone_order):
                rgb_res = resample_1d_or_2d(d[f"zone_{z_name}"], src_fps=fps, dst_fps=CANONICAL_FS)
                mean_c = np.mean(rgb_res, axis=0, keepdims=True) + 1e-5
                rgb_bp = bandpass_zero_phase((rgb_res / mean_c) - 1.0)
                roi_rms = float(np.sqrt(np.mean(rgb_bp ** 2))) + 1e-6
                rgb_sc = np.tanh((rgb_bp / roi_rms) / 4.0) * 4.0
                pos_raw = pos_alg.extract_bvp(rgb_res)
                pos_bp = bandpass_zero_phase(pos_raw)
                pos_sc = np.tanh((pos_bp / (float(np.std(pos_bp)) + 1e-6)) / 4.0) * 4.0
                off = z_idx * 4
                c28[off : off + 3, :] = rgb_sc.T
                c28[off + 3, :] = pos_sc

            cond = np.array([25.0, 85.0, CANONICAL_FS, 35.0, 120.0, 80.0, 98.0, 0.0], dtype=np.float32)
            starts = list(range(0, n30 - CANONICAL_WINDOW + 1, stride))
            if starts[-1] != n30 - CANONICAL_WINDOW:
                starts.append(n30 - CANONICAL_WINDOW)

            wins = np.stack([c28[:, s : s + CANONICAL_WINDOW] for s in starts], axis=0)
            conds = np.repeat(cond[None, :], len(starts), axis=0)
            with torch.no_grad():
                out = OmniPhysNet.predict_ensemble_batch(
                    models,
                    torch.from_numpy(wins).to(device),
                    torch.from_numpy(conds).to(device),
                )
            waves = out["waveform"].cpu().numpy()

            acc = np.zeros(n30, dtype=np.float64)
            wsum = np.zeros(n30, dtype=np.float64)
            win_h = np.hanning(CANONICAL_WINDOW)
            for s, wv in zip(starts, waves):
                acc[s : s + CANONICAL_WINDOW] += wv * win_h
                wsum[s : s + CANONICAL_WINDOW] += win_h
            wave30 = acc / np.maximum(wsum, 1e-6)
            wave_orig = np.interp(np.linspace(0.0, 1.0, n_orig), np.linspace(0.0, 1.0, n30), wave30).astype(np.float32)
            np.save(str(anc_path), wave_orig)
            rc["anchor"] = anc_rel
        except Exception:
            pass
        out_rows.append(rc)
        if i % 50 == 0 or i == len(rows):
            print(f"  [ANCHORS {i}/{len(rows)}] elapsed={(time.time()-t0):.1f}s", flush=True)

    labels_omni = OUT_ROOT / "labels_omni.csv"
    write_labels_csv(out_rows, labels_omni)
    n_with = sum(1 for r in out_rows if r.get("anchor"))
    print(f"[ANCHORS DONE] {n_with}/{len(out_rows)} anchors saved -> {labels_omni}", flush=True)


def cmd_train(args) -> None:
    labels_file = OUT_ROOT / (args.labels_name or "labels.csv")
    out_dir = OUT_ROOT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(REPO_DIR / "round2" / "train_spo2_v3.py"),
        "--labels", str(labels_file),
        "--out", str(out_dir),
        "--parts", args.parts,
        "--steps", str(args.steps),
        "--windows", str(args.windows),
        "--seeds", str(args.seeds),
        "--agree", str(args.agree),
        "--wave", str(args.wave),
    ]
    print("[TRAIN]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=str(REPO_DIR), help="Path to SPC-RRU repository")
    ap.add_argument("--data-root", default=str(DATA_ROOT), help="Path to datasets root containing C6_MCD_rPPG")
    ap.add_argument("--out-root", default=str(OUT_ROOT), help="Output directory for cache_npz, anchors, labels, runs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--cameras", default="IriunWebcam,USBVideo,FullHDwebcam")
    pe.add_argument("--max-videos", type=int, default=None)
    pe.add_argument("--max-frames", type=int, default=2400)
    pe.add_argument("--workers", type=int, default=2)

    pa = sub.add_parser("anchors")

    pt = sub.add_parser("train")
    pt.add_argument("--labels-name", default="labels.csv")
    pt.add_argument("--run-name", default="v3_pos_both")
    pt.add_argument("--parts", default="both", choices=["both", "ratios", "network"])
    pt.add_argument("--steps", type=int, default=600)
    pt.add_argument("--windows", type=int, default=3)
    pt.add_argument("--seeds", type=int, default=3)
    pt.add_argument("--agree", type=float, default=0.3)
    pt.add_argument("--wave", type=float, default=0.1)

    args = ap.parse_args()
    REPO_DIR = Path(args.repo_dir)
    DATA_ROOT = Path(args.data_root)
    OUT_ROOT = Path(args.out_root)
    CACHE_DIR = OUT_ROOT / "cache_npz"
    ANCHOR_DIR = OUT_ROOT / "anchors"
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    if args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "anchors":
        cmd_anchors(args)
    elif args.cmd == "train":
        cmd_train(args)
