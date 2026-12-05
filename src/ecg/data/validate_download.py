"""Step 1 data validation: is the download complete, uncorrupted and readable?

Checks
------
1. Checksums: every file we downloaded matches PhysioNet's SHA256SUMS.txt.
   (records500/ is skipped on purpose; the plan uses 100 Hz only.)
2. Completeness: every file listed in SHA256SUMS (minus records500) is on disk.
3. Inventory: every row in ptbxl_database.csv has a .hea and .dat at 100 Hz,
   and the RECORDS file agrees with the database.
4. Readability: a sample of records loads with wfdb with the expected shape,
   sampling rate, lead names and no NaN/flat leads.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

EXPECTED_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_FS = 100
EXPECTED_LEN = 1000  # 10 s at 100 Hz
EXPECTED_N_RECORDS = 21799  # PTB-XL v1.0.3, per the dataset paper / PhysioNet page
EXPECTED_N_PATIENTS = 18869
RECORD_RE = re.compile(r"records(?:100|500)/\d{5}/\d{5}_(?:lr|hr)")


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_sha256sums(sums_file: Path) -> pd.DataFrame:
    """Parse a `<hash>  <relative path>` file into a DataFrame."""
    rows = []
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(maxsplit=1)
        rows.append((rel.lstrip("*"), digest.lower()))
    return pd.DataFrame(rows, columns=["file", "expected_sha256"])


def verify_checksums(root: Path, exclude_prefixes: tuple[str, ...] = ()) -> pd.DataFrame:
    """Compare every listed file against its expected hash.

    Returns one row per expected file with status in {ok, mismatch, missing}.
    SHA256SUMS.txt itself is not listed in its own file, so it is never checked.
    """
    sums = read_sha256sums(root / "SHA256SUMS.txt")
    if exclude_prefixes:
        sums = sums[~sums["file"].str.startswith(exclude_prefixes)].reset_index(drop=True)
    actual, status = [], []
    for rel, exp in zip(sums["file"], sums["expected_sha256"]):
        p = root / rel
        if not p.exists():
            actual.append(None)
            status.append("missing")
            continue
        got = sha256(p)
        actual.append(got)
        status.append("ok" if got == exp else "mismatch")
    sums["actual_sha256"] = actual
    sums["status"] = status
    return sums


def unexpected_files(root: Path, sums: pd.DataFrame) -> list[str]:
    """Files on disk that are not in SHA256SUMS (excluding the sums file itself)."""
    listed = set(sums["file"])
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    return sorted(on_disk - listed - {"SHA256SUMS.txt"})


def record_inventory(ptbxl_root: Path) -> pd.DataFrame:
    """One row per ECG with whether its 100 Hz .hea/.dat files exist."""
    db = pd.read_csv(ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    base = db["filename_lr"].map(lambda f: ptbxl_root / f)
    return pd.DataFrame(
        {
            "filename_lr": db["filename_lr"],
            "hea_exists": base.map(lambda b: b.with_suffix(".hea").exists()),
            "dat_exists": base.map(lambda b: b.with_suffix(".dat").exists()),
        },
        index=db.index,
    )


def records_file_matches_db(ptbxl_root: Path) -> dict:
    """RECORDS lists both records100 and records500; compare its 100 Hz part to the database.

    Parsed with a regex, not by line: in v1.0.3 the last 100 Hz entry and the first
    500 Hz entry share a line ("...21837_lrrecords500/00000/00001_hr").
    """
    listed = set(RECORD_RE.findall((ptbxl_root / "RECORDS").read_text()))
    listed_lr = {r for r in listed if r.startswith("records100/")}
    db = pd.read_csv(ptbxl_root / "ptbxl_database.csv", usecols=["filename_lr"])
    in_db = set(db["filename_lr"])
    return {
        "n_records_file_100hz": len(listed_lr),
        "n_database": len(in_db),
        "only_in_RECORDS": sorted(listed_lr - in_db)[:10],
        "only_in_database": sorted(in_db - listed_lr)[:10],
        "match": listed_lr == in_db,
    }


@dataclass
class SignalCheck:
    ecg_id: int
    shape: tuple
    fs: int
    leads_ok: bool
    n_nan: int
    n_flat_leads: int
    min_mv: float
    max_mv: float
    units: str


def check_signal(ptbxl_root: Path, ecg_id: int, filename_lr: str) -> SignalCheck:
    sig, fields = wfdb.rdsamp(str(ptbxl_root / filename_lr))
    leads = [s.upper() for s in fields["sig_name"]]
    flat = int((np.nanstd(sig, axis=0) < 1e-6).sum())
    return SignalCheck(
        ecg_id=int(ecg_id),
        shape=tuple(sig.shape),
        fs=int(fields["fs"]),
        leads_ok=leads == EXPECTED_LEADS,
        n_nan=int(np.isnan(sig).sum()),
        n_flat_leads=flat,
        min_mv=float(np.nanmin(sig)),
        max_mv=float(np.nanmax(sig)),
        units=",".join(sorted(set(fields["units"]))),
    )


def check_signal_sample(ptbxl_root: Path, n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Load a reproducible random sample of records and summarise each one."""
    db = pd.read_csv(ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    sample = db.sample(n=min(n, len(db)), random_state=seed)
    rows = [check_signal(ptbxl_root, i, f).__dict__ for i, f in sample["filename_lr"].items()]
    return pd.DataFrame(rows).set_index("ecg_id")
