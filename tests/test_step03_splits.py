"""Step 3: splits. The patient split must never leak; the leaky splits must leak."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg.data import labels as L
from ecg.data import ptbxl as P
from ecg.data import splits as S

MANIFEST = Path(__file__).resolve().parents[1] / "results" / "splits_manifest.json"


def _toy_db(n_pat=300, seed=0):
    """Patients with 1-3 records each, folds assigned per patient (like PTB-XL)."""
    rng = np.random.default_rng(seed)
    rows, eid = [], 1
    for p in range(n_pat):
        fold = int(rng.integers(1, 11))
        for _ in range(int(rng.integers(1, 4))):
            rows.append((eid, p, fold, rng.choice(["SR", "AF", "OTHER"], p=[.8, .1, .1])))
            eid += 1
    db = pd.DataFrame(rows, columns=["ecg_id", "patient_id", "strat_fold", "task_a"]).set_index("ecg_id")
    return db


# ---------- unit tests ----------

def test_patient_split_mapping():
    db = _toy_db()
    s = S.patient_split(db)
    assert set(s.unique()) == set(S.SPLITS)
    assert (s[db.strat_fold == 9] == "val").all() and (s[db.strat_fold == 10] == "test").all()
    assert (s[db.strat_fold <= 8] == "train").all()


def test_overlap_detector_catches_leak():
    db = _toy_db()
    multi = db.patient_id.value_counts().index[db.patient_id.value_counts() > 1][0]
    ids = db.index[db.patient_id == multi]
    db.loc[ids[0], "strat_fold"] = 1
    db.loc[ids[1], "strat_fold"] = 10
    with pytest.raises(S.LeakageError):
        S.patient_split(db)


def test_record_split_same_sizes_and_strata_but_leaks():
    db = _toy_db()
    ref = S.patient_split(db)
    rs = S.record_random_split(db, db.task_a, seed=0)
    assert rs.notna().all()
    pd.testing.assert_frame_equal(pd.crosstab(db.task_a, rs), pd.crosstab(db.task_a, ref))
    with pytest.raises(S.LeakageError):
        S.assert_no_patient_overlap(rs, db.patient_id)


def test_record_split_seeded():
    db = _toy_db()
    a, b, c = (S.record_random_split(db, db.task_a, seed=k) for k in (0, 0, 1))
    assert a.equals(b) and not a.equals(c)
    assert S.fingerprint(a) == S.fingerprint(b) != S.fingerprint(c)


def test_crop_table_and_split():
    db = _toy_db()
    ct = S.crop_table(db.index)
    assert len(ct) == 4 * len(db) and set(ct.start) == {0, 250, 500, 750}
    cs = S.crop_random_split(db, seed=0)
    assert not cs.duplicated(["ecg_id", "start"]).any()
    frac = cs.split.value_counts(normalize=True)
    ref = S.patient_split(db).value_counts(normalize=True)
    assert np.allclose(frac[list(S.SPLITS)], ref[list(S.SPLITS)], atol=1e-3)
    assert S.crop_random_split(db, seed=0).equals(cs)


def test_leakage_report_values():
    db = _toy_db()
    rep = S.leakage_report(S.patient_split(db), db.patient_id)
    assert rep["pct_test_records_patient_in_train"] == 0
    assert rep["pct_test_crops_recording_in_train"] == 0
    rep = S.leakage_report(S.crop_random_split(db, 0), db.patient_id)
    assert rep["pct_test_crops_recording_in_train"] > 90  # 1 - 0.2^3 ≈ 99%


# ---------- data tests ----------

@pytest.fixture(scope="module")
def built(ptbxl_root):
    db = P.load_database(ptbxl_root)
    lab = L.build_labels(db)
    sp = {"patient": S.patient_split(db)}
    for k in (0, 1, 2):
        sp[f"record_seed{k}"] = S.record_random_split(db, lab.task_a, k)
        sp[f"crop_seed{k}"] = S.crop_random_split(db, k)
    return db, lab, sp


@pytest.mark.data
def test_no_patient_overlap_official_folds(built):
    db, _, sp = built
    S.assert_no_patient_overlap(sp["patient"], db.patient_id)
    assert S.leakage_report(sp["patient"], db.patient_id)["pct_test_records_patient_in_train"] == 0


@pytest.mark.data
def test_leaky_splits_actually_leak(built):
    db, _, sp = built
    for k in (0, 1, 2):
        assert S.leakage_report(sp[f"record_seed{k}"], db.patient_id)["pct_test_records_patient_in_train"] > 0
        assert S.leakage_report(sp[f"crop_seed{k}"], db.patient_id)["pct_test_crops_recording_in_train"] > 90
    assert len({S.fingerprint(sp[f"record_seed{k}"]) for k in (0, 1, 2)}) == 3


@pytest.mark.data
def test_record_split_matches_task_a_balance(built):
    db, lab, sp = built
    strata = lab.task_a.astype(object).fillna("none")
    for k in (0, 1, 2):
        pd.testing.assert_frame_equal(pd.crosstab(strata, sp[f"record_seed{k}"]),
                                      pd.crosstab(strata, sp["patient"]))


@pytest.mark.data
def test_splits_match_committed_manifest(built):
    if not MANIFEST.exists():
        pytest.skip("run scripts/make_splits.py first")
    man = json.loads(MANIFEST.read_text())["splits"]
    assert set(man) == set(built[2]), "manifest and expected splits differ"
    for name, sp in built[2].items():
        assert S.fingerprint(sp) == man[name]["sha256"], f"{name} changed; splits not reproducible"
