"""Train/val/test splits: one honest split and two deliberately leaky ones.

patient   - official strat_fold: 1-8 train, 9 val, 10 test. PTB-XL keeps all
            records of a patient in one fold, so no patient crosses splits.
            This is the split every reported number uses.
record    - LEAKY. Records shuffled ignoring patients. Same split sizes and
            class balance as `patient` (stratified on Task A), so the only
            difference is the grouping. Measures patient-level leakage.
crop      - LEAKIER. Each 10 s record is cut into non-overlapping 2.5 s crops
            (4 per record) and *crops* are shuffled, so crops from the same
            recording land in train and test. The "segment first, split later"
            mistake.

Every split function is deterministic given its seed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
FOLD_TO_SPLIT = {**{f: "train" for f in range(1, 9)}, 9: "val", 10: "test"}
CROP_LEN = 250  # 2.5 s at 100 Hz
N_SAMPLES = 1000


class LeakageError(AssertionError):
    pass


def patient_split(db: pd.DataFrame) -> pd.Series:
    """ecg_id -> split from the official folds; raises if a patient crosses splits."""
    if not db["strat_fold"].isin(FOLD_TO_SPLIT).all():
        raise ValueError("strat_fold outside 1..10")
    s = db["strat_fold"].map(FOLD_TO_SPLIT).rename("split")
    assert_no_patient_overlap(s, db["patient_id"])
    return s


def assert_no_patient_overlap(split: pd.Series, patient_id: pd.Series) -> None:
    per_patient = split.groupby(patient_id.loc[split.index]).nunique()
    bad = per_patient[per_patient > 1]
    if len(bad):
        raise LeakageError(f"{len(bad)} patients in more than one split, e.g. {list(bad.index[:5])}")


def record_random_split(db: pd.DataFrame, strata: pd.Series, seed: int) -> pd.Series:
    """LEAKY. Stratified random record split with the same per-stratum sizes as patient_split."""
    ref = patient_split(db)
    strata = strata.loc[db.index].astype(object).fillna("__none__")
    rng = np.random.default_rng(seed)
    out = pd.Series(index=db.index, dtype=object, name="split")
    for stratum in sorted(strata.unique(), key=str):
        ids = db.index[strata == stratum].to_numpy()
        target = ref.loc[ids].value_counts()
        ids = ids[rng.permutation(len(ids))]
        start = 0
        for sp in SPLITS:
            n = int(target.get(sp, 0))
            out.loc[ids[start:start + n]] = sp
            start += n
    return out


def crop_table(index: pd.Index, crop_len: int = CROP_LEN, n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """All non-overlapping crops: one row per (ecg_id, start)."""
    starts = np.arange(0, n_samples - crop_len + 1, crop_len)
    return pd.DataFrame({
        "ecg_id": np.repeat(index.to_numpy(), len(starts)),
        "start": np.tile(starts, len(index)),
    })


def crop_random_split(db: pd.DataFrame, seed: int, crop_len: int = CROP_LEN) -> pd.DataFrame:
    """LEAKIER. Crops shuffled independently, same overall split proportions as patient_split."""
    ref = patient_split(db)
    crops = crop_table(db.index, crop_len)
    frac = ref.value_counts(normalize=True)
    n = len(crops)
    counts = {sp: int(round(frac.get(sp, 0) * n)) for sp in ("val", "test")}
    counts["train"] = n - counts["val"] - counts["test"]
    labels = np.concatenate([[sp] * counts[sp] for sp in SPLITS])
    crops["split"] = labels[np.random.default_rng(seed).permutation(n)]
    return crops


def leakage_report(split: pd.Series | pd.DataFrame, patient_id: pd.Series) -> dict:
    """How much of the test set is 'seen' in training.

    Accepts a record-level Series (ecg_id -> split) or a crop table.
    """
    if isinstance(split, pd.DataFrame):
        rec_train = set(split.loc[split.split == "train", "ecg_id"])
        test_rec = split.loc[split.split == "test", "ecg_id"].unique()
        test_crops = split[split.split == "test"]
        crop_seen = float(test_crops.ecg_id.isin(rec_train).mean())
    else:
        rec_train = set(split.index[split == "train"])
        test_rec = split.index[split == "test"].to_numpy()
        crop_seen = 0.0
    pat_train = set(patient_id.loc[list(rec_train)])
    test_pat = patient_id.loc[test_rec]
    return {
        "n_test_records": int(len(test_rec)),
        "pct_test_records_patient_in_train": 100 * float(test_pat.isin(pat_train).mean()),
        "pct_test_patients_in_train": 100 * float(pd.Series(test_pat.unique()).isin(pat_train).mean()),
        "pct_test_records_recording_in_train": 100 * float(pd.Series(test_rec).isin(rec_train).mean()),
        "pct_test_crops_recording_in_train": 100 * crop_seen,
    }


def fingerprint(split: pd.Series | pd.DataFrame) -> str:
    """Order-independent sha256 of a split, for the reproducibility manifest."""
    if isinstance(split, pd.Series):
        rows = sorted(f"{i}:{s}" for i, s in split.items())
    else:
        rows = sorted(f"{e}:{st}:{s}" for e, st, s in split[["ecg_id", "start", "split"]].itertuples(index=False))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()
