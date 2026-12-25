"""Multi-dataset direct-from-Drive extractor for Round 2 SpO2 (RAC-Net v3).

Extracts all usable SpO2-labelled datasets under --data-root:
  - C1_DLCN      (128x128 .h5 clips, imgs + bvp + spo2, 98 subjects, 30 fps)
  - Patial C1_PhysDrive (AFH1/{AS..CT} RGB.mp4 + Label/SPO2.mat + Label/BVP.mat)
  - MPU-rPPG     (4 .mp4 + Output.csv pairs; skips 7.25 GB .mkv to protect disk space)
  - Keeps existing C6_MCD_rPPG rows from <out-root>/labels.csv untouched.

Hard safety guard: stops reading new Drive files if C: free space drops below --min-c-gb.
Zero deletions, zero git operations, aggregate-only logging.
"""

import argparse
import csv
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio

WORK_ROOT = Path(os.environ.get("SPO2_WORK_ROOT", Path.cwd()))
REPO_DIR = Path(os.environ.get("SPC_RRU_DIR", WORK_ROOT / "SPC-RRU-main"))
DATA_ROOT = Path(os.environ.get("SPO2_DATA_ROOT", WORK_ROOT / "datasets"))
OUT_ROOT = Path(os.environ.get("SPO2_OUT_ROOT", WORK_ROOT / "runs"))
CACHE_DIR = OUT_ROOT / "cache_npz"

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


def c_free_gb() -> float:
    return shutil.disk_usage("C:/").free / 1e9


def clean_spo2_median(arr) -> str:
    v = np.asarray(arr, dtype=np.float64).ravel()
    v = v[np.isfinite(v) & (v >= 70.0) & (v <= 100.0) & (v != 127.0)]
    if v.size == 0:
        return ""
    return f"{float(np.median(v)):.2f}"


def _box_mean(frame: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
    h, w, _ = frame.shape
    patch = frame[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
    if patch.size == 0:
        return np.zeros(3, dtype=np.float32)
    return patch.mean(axis=(0, 1)).astype(np.float32)


def extract_dlcn(min_c_gb: float, max_per_subj: int = 2, max_files: int = 220) -> list[dict]:
    """Extract C1_DLCN 128x128 pre-cropped face .h5 clips using fixed anatomical boxes."""
    dlcn_dir = DATA_ROOT / "C1_DLCN"
    if not dlcn_dir.is_dir():
        return []
    h5_all = sorted(dlcn_dir.glob("*.h5"))
    # Round-robin across all 98 subjects first so we maximize subject diversity within disk budget
    by_subj: dict[str, list[Path]] = {}
    for p in h5_all:
        by_subj.setdefault(p.stem.split("_")[0], []).append(p)
    queue: list[Path] = []
    for k in range(max_per_subj):
        for sid in sorted(by_subj.keys()):
            if k < len(by_subj[sid]):
                queue.append(by_subj[sid][k])
    if max_files is not None:
        queue = queue[:max_files]

    print(f"[DLCN] Queue={len(queue)} .h5 clips across {len({p.stem.split('_')[0] for p in queue})} subjects", flush=True)
    rows = []
    t0 = time.time()
    checked_order = False
    is_bgr = False

    for i, p in enumerate(queue, 1):
        stem = p.stem
        sid = stem.split("_")[0]
        fname = f"dlcn_{stem}.npz"
        out_npz = CACHE_DIR / fname

        # If not yet cached on P:, check C: free space before touching Drive file
        if not out_npz.exists() and c_free_gb() < min_c_gb:
            print(f"[DLCN] STOP guard triggered: C: free={c_free_gb():.2f} GB < {min_c_gb:.2f} GB after {len(rows)} clips", flush=True)
            break

        try:
            with h5py.File(str(p), "r") as f:
                spo2_str = clean_spo2_median(f["spo2"][:])
                if not spo2_str:
                    continue
                if out_npz.exists() and out_npz.stat().st_size > 2048:
                    rows.append({
                        "file": f"cache_npz/{fname}",
                        "subject": f"dlcn_{sid}",
                        "session": f"dlcn_{stem}",
                        "source": "dlcn",
                        "spo2": spo2_str,
                        "condition": "clean",
                        "anchor": "",
                    })
                    continue

                imgs = f["imgs"][:]
                bvp = np.asarray(f["bvp"][:], dtype=np.float32)

            if imgs.ndim != 4 or imgs.shape[0] < 360:
                continue
            # One-time channel order check (RGB vs BGR): skin normally has R > B in central face
            if not checked_order:
                mid = imgs[:, 32:96, 32:96, :].mean(axis=(0, 1, 2))
                is_bgr = bool(mid[2] > mid[0])
                print(f"[DLCN] Channel check mean=[{mid[0]:.1f},{mid[1]:.1f},{mid[2]:.1f}] -> {'BGR->RGB' if is_bgr else 'RGB'}", flush=True)
                checked_order = True
            if is_bgr:
                imgs = imgs[..., ::-1]

            n = imgs.shape[0]
            fps = 30.0
            # Vectorized anatomical 8-zone pooling over 128x128 pre-cropped face frames
            def _z(y0, y1, x0, x1):
                h, w = imgs.shape[1], imgs.shape[2]
                return imgs[:, int(h * y0) : int(h * y1), int(w * x0) : int(w * x1), :].mean(axis=(1, 2)).astype(np.float32)

            save_dict = {
                "zone_forehead": _z(0.08, 0.28, 0.22, 0.78),
                "zone_left_forehead": _z(0.08, 0.28, 0.18, 0.44),
                "zone_glabella": _z(0.24, 0.36, 0.38, 0.62),
                "zone_right_forehead": _z(0.08, 0.28, 0.56, 0.82),
                "zone_left_periocular": _z(0.32, 0.46, 0.18, 0.42),
                "zone_right_periocular": _z(0.32, 0.46, 0.58, 0.82),
                "zone_left_cheek": _z(0.46, 0.68, 0.16, 0.42),
                "zone_right_cheek": _z(0.46, 0.68, 0.58, 0.84),
                "fps": np.float32(fps),
                "n_frames": np.int32(n),
                "locked_fraction": np.float32(1.0),
            }
            if bvp.ndim == 1 and len(bvp) >= n and np.isfinite(bvp[:n]).all() and float(np.std(bvp[:n])) > 1e-4:
                save_dict["ppg_wave"] = bvp[:n]

            tmp = out_npz.with_suffix(".tmp.npz")
            np.savez_compressed(str(tmp), **save_dict)
            os.replace(tmp, out_npz)
            rows.append({
                "file": f"cache_npz/{fname}",
                "subject": f"dlcn_{sid}",
                "session": f"dlcn_{stem}",
                "source": "dlcn",
                "spo2": spo2_str,
                "condition": "clean",
                "anchor": "",
            })
        except Exception:
            continue

        if i % 20 == 0 or i == len(queue):
            print(f"  [DLCN {i}/{len(queue)}] usable={len(rows)} | C_free={c_free_gb():.2f} GB | elapsed={(time.time()-t0)/60:.1f} min", flush=True)

    return rows


def _extract_video_8zone(vid_path: Path, out_npz: Path, ppg_arr=None, max_frames: int = 2400) -> bool:
    if out_npz.exists() and out_npz.stat().st_size > 2048:
        return True
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        return False
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not (5.0 <= fps <= 240.0):
        fps = 30.0
    tracker = FacialROITracker(
        detect_interval=20,
        yunet_model_path=str(YUNET_PATH) if YUNET_PATH.exists() else None,
    )
    traces = {k: [] for k in ZONE_KEYS}
    confs = []
    idx = 0
    while idx < max_frames:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        res = tracker.track_and_extract(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        confs.append(float(res["confidence"]))
        for zk, tk in zip(ZONE_KEYS, TRACKER_NAMES):
            traces[zk].append(res["mean_rgb"][tk])
        idx += 1
    cap.release()

    n = len(traces["zone_forehead"])
    if n < max(300, int(round(10.5 * fps))) or (float(np.mean(confs)) if confs else 0.0) < 0.40:
        return False
    save_dict = {k: np.array(v, dtype=np.float32) for k, v in traces.items()}
    save_dict["fps"] = np.float32(fps)
    save_dict["n_frames"] = np.int32(n)
    save_dict["locked_fraction"] = np.float32(float(np.mean(confs)))
    if ppg_arr is not None and len(ppg_arr) >= 100:
        pr = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(ppg_arr)), ppg_arr).astype(np.float32)
        if np.isfinite(pr).all() and float(np.std(pr)) > 1e-4:
            save_dict["ppg_wave"] = pr
    tmp = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(str(tmp), **save_dict)
    os.replace(tmp, out_npz)
    return True


def _load_mat_1d(path: Path):
    if not path.exists():
        return None
    try:
        d = sio.loadmat(str(path))
        for k, v in d.items():
            if not k.startswith("__") and np.ndim(v) >= 1:
                return np.asarray(v, dtype=np.float32).squeeze()
    except Exception:
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                return np.asarray(f[k], dtype=np.float32).squeeze()
    return None


def extract_physdrive(min_c_gb: float) -> list[dict]:
    pd_root = DATA_ROOT / "Patial C1_PhysDrive"
    if not pd_root.is_dir():
        return []
    rows = []
    for vid_path in sorted(pd_root.rglob("RGB.mp4")):
        ses_dir = vid_path.parent
        lbl_dir = ses_dir / "Label"
        spo2_str = clean_spo2_median(_load_mat_1d(lbl_dir / "SPO2.mat"))
        if not spo2_str:
            continue
        tag = f"physdrive_{ses_dir.parent.name}_{ses_dir.name}"
        fname = f"{tag}.npz"
        out_npz = CACHE_DIR / fname
        if not out_npz.exists() and c_free_gb() < min_c_gb:
            print(f"[PHYSDRIVE] STOP guard: C_free={c_free_gb():.2f} GB", flush=True)
            break
        bvp = _load_mat_1d(lbl_dir / "BVP.mat")
        if _extract_video_8zone(vid_path, out_npz, ppg_arr=bvp, max_frames=2400):
            rows.append({
                "file": f"cache_npz/{fname}",
                "subject": f"pd_{ses_dir.parent.name}",
                "session": tag,
                "source": "physdrive",
                "spo2": spo2_str,
                "condition": "clean",
                "anchor": "",
            })
    print(f"[PHYSDRIVE] usable={len(rows)} | C_free={c_free_gb():.2f} GB", flush=True)
    return rows


def extract_mpu(min_c_gb: float) -> list[dict]:
    """Match MPU-rPPG .mp4 videos to Output.csv (skips 7.25 GB .mkv to protect C: space)."""
    mpu_dir = DATA_ROOT / "MPU-rPPG"
    if not mpu_dir.is_dir():
        return []
    csvs = sorted(mpu_dir.glob("*_Output.csv"))
    mp4s = sorted(mpu_dir.glob("*_Output.mp4"))
    rows = []
    for vid_path in mp4s:
        vid_id = int(vid_path.stem.split("_")[0])
        # Match nearest preceding CSV ID (e.g. 55553414_Output.csv -> 55553417_Output.mp4)
        cand_csvs = [c for c in csvs if int(c.stem.split("_")[0]) < vid_id and (vid_id - int(c.stem.split("_")[0])) <= 10]
        if not cand_csvs:
            continue
        csv_path = max(cand_csvs, key=lambda c: int(c.stem.split("_")[0]))
        df = pd.read_csv(csv_path)
        spo2_str = clean_spo2_median(df["SPO2"].values)
        if not spo2_str:
            continue
        fname = f"mpu_{vid_id}.npz"
        out_npz = CACHE_DIR / fname
        if not out_npz.exists() and c_free_gb() < min_c_gb:
            print(f"[MPU] STOP guard: C_free={c_free_gb():.2f} GB", flush=True)
            break
        ppg = pd.to_numeric(df["PPG"], errors="coerce").fillna(0.0).values.astype(np.float32)
        if _extract_video_8zone(vid_path, out_npz, ppg_arr=ppg, max_frames=2400):
            rows.append({
                "file": f"cache_npz/{fname}",
                "subject": f"mpu_{vid_id}",
                "session": f"mpu_{vid_id}",
                "source": "mpu",
                "spo2": spo2_str,
                "condition": "clean",
                "anchor": "",
            })
    print(f"[MPU] usable={len(rows)} | C_free={c_free_gb():.2f} GB", flush=True)
    return rows


def main():
    global REPO_DIR, DATA_ROOT, OUT_ROOT, CACHE_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=str(REPO_DIR), help="Path to SPC-RRU repository")
    ap.add_argument("--data-root", default=str(DATA_ROOT), help="Path to datasets root")
    ap.add_argument("--out-root", default=str(OUT_ROOT), help="Output directory for cache_npz and labels")
    ap.add_argument("--min-c-gb", type=float, default=5.0)
    ap.add_argument("--dlcn-per-subj", type=int, default=2)
    ap.add_argument("--dlcn-max", type=int, default=220)
    args = ap.parse_args()
    REPO_DIR = Path(args.repo_dir)
    DATA_ROOT = Path(args.data_root)
    OUT_ROOT = Path(args.out_root)
    CACHE_DIR = OUT_ROOT / "cache_npz"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Start C_free={c_free_gb():.2f} GB (stop guard={args.min_c_gb:.2f} GB)", flush=True)

    # Load existing MCD rows (zero re-extraction)
    base_csv = OUT_ROOT / "labels.csv"
    mcd_rows = []
    if base_csv.exists():
        with open(base_csv, "r", newline="") as f:
            mcd_rows = list(csv.DictReader(f))
    print(f"[MCD] kept existing={len(mcd_rows)} rows", flush=True)

    pd_rows = extract_physdrive(args.min_c_gb)
    mpu_rows = extract_mpu(args.min_c_gb)
    dlcn_rows = extract_dlcn(args.min_c_gb, max_per_subj=args.dlcn_per_subj, max_files=args.dlcn_max)

    all_rows = mcd_rows + pd_rows + mpu_rows + dlcn_rows
    out_csv = OUT_ROOT / "labels_all_datasets.csv"
    tmp = out_csv.with_suffix(".tmp.csv")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "subject", "session", "source", "spo2", "condition", "anchor"])
        w.writeheader()
        w.writerows(sorted(all_rows, key=lambda r: (r["source"], r["file"])))
    os.replace(tmp, out_csv)

    by_src = {}
    for r in all_rows:
        by_src.setdefault(r["source"], []).append(r)
    print(f"\n[ALL DATASETS DONE] -> {out_csv}", flush=True)
    for src, rs in sorted(by_src.items()):
        s = np.array([float(x["spo2"]) for x in rs])
        print(
            f"  {src:10s}: n={len(rs):4d} subj={len({x['subject'] for x in rs}):3d} "
            f"sess={len({x['session'] for x in rs}):3d} spo2=[{s.min():.1f},{np.median(s):.1f},{s.max():.1f}] lt95={int((s<95).sum())}",
            flush=True,
        )
    print(f"Final C_free={c_free_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
