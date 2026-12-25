"""Build Round 2 SpO2 labels CSV from the organizers' hospital metadata & caches.

Strictly keeps the 47 locked Round 1 held-out hospital subjects out, never uses
ground_truth_spo2 stored inside .npz files, and prints aggregate totals only.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_clinical_omniphys import (
    collect_quality_real_recordings,
    get_subject_group_id,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "round2" / "runs" / "clinical_labels.csv"))
    args = ap.parse_args()

    meta_csv = ROOT / "data" / "organizer_dataset" / "organizer_clinical_metadata.csv"
    org_dir = ROOT / "data" / "cached_features" / "organizer"
    if not meta_csv.exists() or not org_dir.is_dir():
        print("Hospital data is not on this PC (missing data/organizer_dataset/organizer_clinical_metadata.csv or data/cached_features/organizer/).")
        sys.exit(2)

    tr_all, va_all = collect_quality_real_recordings(True, True, True, True)
    tr_org = [p for p in tr_all if "organizer" in p.parts]
    va_org = [p for p in va_all if "organizer" in p.parts]
    print(f"Split check -> train organizer: {len(tr_org)} | locked organizer: {len(va_org)}")
    if len(tr_org) != 145 or len(va_org) != 47:
        sys.exit(f"STOP: expected 145 training and 47 locked hospital recordings, got {len(tr_org)} / {len(va_org)}.")

    locked_gids = {get_subject_group_id(p) for p in va_org}
    df = pd.read_csv(meta_csv)
    spo2_lookup = {}
    for _, r in df.iterrows():
        sid = str(r["ID"]).strip()
        val = pd.to_numeric(r.get("SpO2"), errors="coerce")
        if pd.notna(val) and 70.0 <= float(val) <= 100.0:
            spo2_lookup[sid] = float(val)

    rows = []
    vals = []
    for p in sorted(tr_org):
        gid = get_subject_group_id(p)
        if gid in locked_gids:
            continue
        rid = p.stem
        if rid not in spo2_lookup:
            continue
        sp = spo2_lookup[rid]
        vals.append(sp)
        rows.append({
            "file": str(p.resolve()),
            "subject": gid,
            "session": rid,
            "source": "clinical",
            "spo2": f"{sp:.2f}",
            "condition": "clean",
            "anchor": "",
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "subject", "session", "source", "spo2", "condition", "anchor"])
        w.writeheader()
        w.writerows(rows)

    v = np.array(vals, dtype=np.float64)
    med = float(np.median(v)) if len(v) else float("nan")
    med_mae = float(np.abs(v - med).mean()) if len(v) else float("nan")
    print(
        f"clinical: recordings={len(rows)} people={len({r['subject'] for r in rows})} | "
        f"SpO2 min={v.min():.1f} med={med:.1f} max={v.max():.1f} sd={v.std():.3f} | "
        f"below_95={int((v < 95.0).sum())} | median_guess_mae={med_mae:.3f}"
    )


if __name__ == "__main__":
    main()
