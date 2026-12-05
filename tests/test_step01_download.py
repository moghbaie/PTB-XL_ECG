"""Step 1: download integrity.

Unit tests (synthetic files) check the validators themselves catch problems.
Data tests (marked `data`) check the real download.
"""
import hashlib

import pandas as pd
import pytest

from ecg.data import validate_download as vd


# ---------- unit tests: the validators must catch bad data ----------

def _make_tree(tmp_path, files: dict[str, bytes], corrupt: str | None = None, drop: str | None = None):
    lines = []
    for rel, content in files.items():
        lines.append(f"{hashlib.sha256(content).hexdigest()} {rel}")
        if rel == drop:
            continue
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content + (b"x" if rel == corrupt else b""))
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return tmp_path


FILES = {"a.csv": b"1,2,3", "records100/00000/1_lr.dat": b"\x00\x01", "records500/x.dat": b"big"}


def test_checksums_all_ok(tmp_path):
    root = _make_tree(tmp_path, FILES)
    res = vd.verify_checksums(root)
    assert (res["status"] == "ok").all()
    assert len(res) == 3


def test_checksum_detects_corruption(tmp_path):
    root = _make_tree(tmp_path, FILES, corrupt="a.csv")
    res = vd.verify_checksums(root).set_index("file")
    assert res.loc["a.csv", "status"] == "mismatch"
    assert res.loc["records100/00000/1_lr.dat", "status"] == "ok"


def test_checksum_detects_missing(tmp_path):
    root = _make_tree(tmp_path, FILES, drop="a.csv")
    res = vd.verify_checksums(root).set_index("file")
    assert res.loc["a.csv", "status"] == "missing"


def test_exclude_prefix_skips_records500(tmp_path):
    root = _make_tree(tmp_path, FILES, drop="records500/x.dat")
    res = vd.verify_checksums(root, exclude_prefixes=("records500/",))
    assert not res["file"].str.startswith("records500/").any()
    assert (res["status"] == "ok").all()


def test_unexpected_files_flagged(tmp_path):
    root = _make_tree(tmp_path, FILES)
    (root / "stray.tmp").write_text("?")
    res = vd.verify_checksums(root)
    assert vd.unexpected_files(root, res) == ["stray.tmp"]


def test_records_parser_handles_missing_newline(tmp_path):
    # PTB-XL v1.0.3 RECORDS has "..._lrrecords500/..." on one line.
    (tmp_path / "RECORDS").write_text(
        "records100/00000/00001_lr\nrecords100/00000/00002_lrrecords500/00000/00001_hr\n"
        "records500/00000/00002_hr\n"
    )
    pd.DataFrame({"filename_lr": ["records100/00000/00001_lr", "records100/00000/00002_lr"]}).to_csv(
        tmp_path / "ptbxl_database.csv", index=False
    )
    r = vd.records_file_matches_db(tmp_path)
    assert r["match"] and r["n_records_file_100hz"] == 2


# ---------- data tests: the real download ----------

@pytest.mark.data
def test_ptbxl_checksums(ptbxl_root):
    res = vd.verify_checksums(ptbxl_root, exclude_prefixes=("records500/",))
    bad = res[res["status"] != "ok"]
    assert bad.empty, f"{len(bad)} bad files, e.g.\n{bad.head()}"
    assert vd.unexpected_files(ptbxl_root, res) == []


@pytest.mark.data
def test_ptbxl_plus_checksums(ptbxl_plus_root):
    res = vd.verify_checksums(ptbxl_plus_root)
    bad = res[res["status"] != "ok"]
    assert bad.empty, f"{len(bad)} bad files, e.g.\n{bad.head()}"


@pytest.mark.data
def test_record_and_patient_counts(ptbxl_root):
    db = pd.read_csv(ptbxl_root / "ptbxl_database.csv")
    assert len(db) == vd.EXPECTED_N_RECORDS
    assert db["ecg_id"].is_unique
    assert db["patient_id"].nunique() == vd.EXPECTED_N_PATIENTS


@pytest.mark.data
def test_every_record_has_100hz_files(ptbxl_root):
    inv = vd.record_inventory(ptbxl_root)
    assert inv["hea_exists"].all() and inv["dat_exists"].all()


@pytest.mark.data
def test_records_file_matches_database(ptbxl_root):
    assert vd.records_file_matches_db(ptbxl_root)["match"]


@pytest.mark.data
def test_signal_sample_well_formed(ptbxl_root):
    s = vd.check_signal_sample(ptbxl_root, n=200, seed=0)
    assert (s["shape"] == (vd.EXPECTED_LEN, 12)).all()
    assert (s["fs"] == vd.EXPECTED_FS).all()
    assert s["leads_ok"].all()
    assert (s["n_nan"] == 0).all()
    assert (s["units"] == "mV").all()
