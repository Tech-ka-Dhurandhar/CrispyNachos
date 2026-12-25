"""Read-only aggregate audit of remaining datasets (no raw video copies)."""
import argparse
import pathlib
import h5py
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", required=True, help="Path to root folder containing C1_DLCN and MPU-rPPG")
args = ap.parse_args()
root = pathlib.Path(args.data_root)

print("=== C1_DLCN ===")
h5s = sorted((root / "C1_DLCN").glob("*.h5"))
subjs = sorted({p.stem.split("_")[0] for p in h5s})
print(f"total_h5={len(h5s)} unique_subject_prefixes={len(subjs)} sample={subjs[:10]} ... {subjs[-5:]}")
for p in h5s[:6]:
    with h5py.File(str(p), "r") as f:
        s = np.asarray(f["spo2"], dtype=float)
        h = np.asarray(f["hr"], dtype=float)
        b = np.asarray(f["bvp"], dtype=float)
        print(
            f"  {p.name}: imgs={f['imgs'].shape} "
            f"spo2=[{np.nanmin(s):.1f}, {np.nanmedian(s):.1f}, {np.nanmax(s):.1f}] "
            f"hr=[{np.nanmin(h):.1f}, {np.nanmax(h):.1f}] bvp_std={np.nanstd(b):.3f}"
        )

print("\n=== MPU-rPPG CSVs ===")
for c in sorted((root / "MPU-rPPG").glob("*.csv")):
    df = pd.read_csv(c)
    spo2_cols = [col for col in df.columns if "spo" in col.lower() or "sat" in col.lower() or "o2" in col.lower()]
    print(f"  {c.name}: rows={len(df)} cols={list(df.columns)[:15]} spo2_cols={spo2_cols}")
    for sc in spo2_cols:
        v = pd.to_numeric(df[sc], errors="coerce").dropna()
        if len(v):
            print(f"    {sc}: valid={len(v)} min={v.min():.1f} med={v.median():.1f} max={v.max():.1f}")
