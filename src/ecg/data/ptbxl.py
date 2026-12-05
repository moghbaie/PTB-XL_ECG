"""Load PTB-XL metadata and 100 Hz signals.

Signals are read with wfdb.read_record (rdsamp is deprecated in wfdb 6.x) and
validated on read: 1000 samples x 12 leads, 100 Hz, mV, standard lead order.
The full signal array (21,799 x 1000 x 12 float32, ~1 GB) is cached as a .npy
memmap so later steps load it in seconds.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PTBXL = ROOT / "data" / "ptb-xl"
DEFAULT_CACHE = ROOT / "data" / "cache"

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100
N_SAMPLES = 1000


def parse_scp_codes(s: str) -> dict[str, float]:
    """'{'NORM': 100.0, 'SR': 0.0}' -> dict. literal_eval only (no eval)."""
    d = ast.literal_eval(s)
    if not isinstance(d, dict):
        raise ValueError(f"scp_codes is not a dict: {s!r}")
    return {str(k): float(v) for k, v in d.items()}


def load_database(root: Path = DEFAULT_PTBXL) -> pd.DataFrame:
    """ptbxl_database.csv indexed by ecg_id, with scp_codes parsed to dicts."""
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    if not (db["patient_id"] % 1 == 0).all():
        raise ValueError("non-integer patient_id")
    db["patient_id"] = db["patient_id"].astype("int64")
    db["scp_codes"] = db["scp_codes"].map(parse_scp_codes)
    db["recording_date"] = pd.to_datetime(db["recording_date"])
    return db


def load_scp_statements(root: Path = DEFAULT_PTBXL) -> pd.DataFrame:
    return pd.read_csv(root / "scp_statements.csv", index_col=0)


def read_signal(path: str | Path) -> np.ndarray:
    """One record as (1000, 12) float32 in mV; raises if the format is unexpected."""
    rec = wfdb.read_record(str(path), layout="uniform", resolution=32)
    meta = rec.metadata
    names = [s.name.upper() for s in meta.signals]
    units = {s.units for s in meta.signals}
    if meta.fs != FS:
        raise ValueError(f"{path}: fs={meta.fs}, expected {FS}")
    if names != LEADS:
        raise ValueError(f"{path}: leads {names}")
    if units != {"mV"}:
        raise ValueError(f"{path}: units {units}")
    x = np.asarray(rec.signals.values, dtype=np.float32)
    if x.shape != (N_SAMPLES, len(LEADS)):
        raise ValueError(f"{path}: shape {x.shape}")
    return x


def load_signals(
    db: pd.DataFrame,
    root: Path = DEFAULT_PTBXL,
    cache_dir: Path | None = DEFAULT_CACHE,
    rebuild: bool = False,
) -> np.ndarray:
    """All signals for the rows of `db`, in db order: (N, 1000, 12) float32.

    With cache_dir, the full dataset is cached once (keyed by ecg_id) and the
    requested rows are taken from the memmap.
    """
    if cache_dir is None:
        return np.stack([read_signal(root / f) for f in db["filename_lr"]])

    cache_dir.mkdir(parents=True, exist_ok=True)
    x_path, id_path = cache_dir / "signals100.npy", cache_dir / "signals100_ecg_id.npy"
    if rebuild or not (x_path.exists() and id_path.exists()):
        full = load_database(root)
        tmp = cache_dir / "signals100.tmp.npy"
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                       shape=(len(full), N_SAMPLES, len(LEADS)))
        for i, f in enumerate(full["filename_lr"]):
            mm[i] = read_signal(root / f)
        mm.flush()
        del mm
        tmp.replace(x_path)
        np.save(id_path, full.index.to_numpy())

    ids = np.load(id_path)
    pos = pd.Series(np.arange(len(ids)), index=ids)
    missing = db.index.difference(pos.index)
    if len(missing):
        raise KeyError(f"{len(missing)} ecg_ids not in cache, e.g. {list(missing[:5])}")
    mm = np.load(x_path, mmap_mode="r")
    return mm[pos.loc[db.index].to_numpy()]
