"""Build all splits and write a reproducibility manifest.

    python scripts/make_splits.py [--seeds 0 1 2]

Leaky-split seeds are paired with model training seeds (seed k split <-> seed k model).
Writes data/processed/splits/{patient,record_seed<S>,crop_seed<S>}.parquet and
results/splits_manifest.json (committed). tests/test_step03_splits.py rebuilds the
splits and checks they match the manifest fingerprints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecg.data import labels as L
from ecg.data import ptbxl as P
from ecg.data import splits as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "splits"
MANIFEST = ROOT / "results" / "splits_manifest.json"


DEFAULT_SEEDS = (0, 1, 2)


def build(seeds=DEFAULT_SEEDS) -> tuple[dict, "pd.DataFrame"]:
    db = P.load_database()
    lab = L.build_labels(db)
    out = {"patient": S.patient_split(db)}
    for seed in seeds:
        out[f"record_seed{seed}"] = S.record_random_split(db, lab["task_a"], seed)
    for seed in seeds:
        out[f"crop_seed{seed}"] = S.crop_random_split(db, seed)
    return out, db


def main(seeds=DEFAULT_SEEDS) -> dict:
    splits, db = build(seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"seeds": list(seeds), "crop_len_samples": S.CROP_LEN, "splits": {}}
    for name, sp in splits.items():
        df = sp.to_frame() if hasattr(sp, "to_frame") else sp
        df.to_parquet(OUT / f"{name}.parquet")
        counts = (sp if hasattr(sp, "to_frame") else sp["split"]).value_counts()
        manifest["splits"][name] = {
            "sha256": S.fingerprint(sp),
            "counts": {k: int(counts.get(k, 0)) for k in S.SPLITS},
            "leakage": S.leakage_report(sp, db["patient_id"]),
        }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    m = main(tuple(ap.parse_args().seeds))
    for name, v in m["splits"].items():
        print(f"{name:14s} {v['sha256'][:12]}  {v['counts']}  "
              f"patient-leak {v['leakage']['pct_test_records_patient_in_train']:.1f}%")
