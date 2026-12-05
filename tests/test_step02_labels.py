"""Step 2: loader and labels."""
import warnings

import numpy as np
import pandas as pd
import pytest
import wfdb

from ecg.data import labels as L
from ecg.data import ptbxl as P


# ---------- unit tests: label rules ----------

@pytest.mark.parametrize("codes, expected", [
    ({"SR": 0.0}, "SR"),
    ({"NORM": 100.0, "SR": 0.0}, "SR"),             # non-rhythm codes ignored
    ({"AFIB": 0.0}, "AF"),                          # likelihood 0 still counts
    ({"AFIB": 100.0, "AFLT": 0.0}, "AF"),           # AFIB wins over AFLT
    ({"AFLT": 0.0}, "OTHER"),                       # flutter alone -> other
    ({"AFIB": 0.0, "PACE": 0.0}, "AF"),
    ({"SR": 0.0, "BIGU": 0.0}, "OTHER"),            # SR + ectopy is not normal sinus
    ({"STACH": 0.0}, "OTHER"),
    ({"SBRAD": 0.0, "SARRH": 0.0}, "OTHER"),
    ({"NORM": 100.0}, None),                        # no rhythm code -> excluded
    ({}, None),
])
def test_task_a_rules(codes, expected):
    assert L.task_a_label(L.rhythm_set(codes)) == expected


def _db(rows):
    return pd.DataFrame(
        {"patient_id": range(len(rows)), "strat_fold": 1, "scp_codes": rows},
        index=pd.Index(range(1, len(rows) + 1), name="ecg_id"),
    )


def test_build_labels_columns_and_invariants():
    lab = L.build_labels(_db([{"SR": 0}, {"AFIB": 0, "AFLT": 0}, {"AFLT": 0}, {"NORM": 100}]))
    assert list(lab["task_a"].iloc[:3]) == ["SR", "AF", "OTHER"]
    assert pd.isna(lab["task_a"].iloc[3])
    assert list(lab["task_a_int"]) == [0, 1, 2, -1]
    assert list(lab["af"]) == [False, True, False, False]
    assert list(lab["af_or_flutter"]) == [False, True, True, False]
    assert list(lab["has_rhythm"]) == [True, True, True, False]
    assert lab.loc[2, ["B_AFIB", "B_AFLT"]].tolist() == [1, 1]
    assert L.task_b_matrix(lab).shape == (3, 12)
    assert list(L.task_b_matrix(lab).columns) == [f"B_{c}" for c in L.RHYTHM_CODES]


def test_cooccurrence_does_not_overflow():
    lab = L.build_labels(_db([{"SR": 0}] * 300))
    B = L.task_b_matrix(lab)
    assert B.T.dot(B).loc["B_SR", "B_SR"] == 300


def test_report_mentions_af_flag():
    db = _db([{"SR": 0}, {"NORM": 100}, {"AFIB": 0}, {"SR": 0}])
    db["report"] = ["sinusrhythmus normales ekg", "fÖrmaksflimmer med hÖg kammarfrekvens".lower(),
                    "vorhofflimmern", "sinus rhythm. normal ecg"]
    assert list(L.build_labels(db)["report_mentions_af"]) == [False, True, True, False]


def test_check_rhythm_codes_detects_change():
    scp = pd.DataFrame({"rhythm": [1] * 11 + [None]}, index=L.RHYTHM_CODES)
    with pytest.raises(ValueError):
        L.check_rhythm_codes(scp)


def test_parse_scp_codes():
    assert P.parse_scp_codes("{'NORM': 100.0, 'SR': 0}") == {"NORM": 100.0, "SR": 0.0}
    with pytest.raises(ValueError):
        P.parse_scp_codes("['NORM']")
    with pytest.raises((ValueError, SyntaxError)):
        P.parse_scp_codes("__import__('os')")


# ---------- unit tests: read_signal rejects bad records ----------

def _write(tmp_path, fs=100, n=1000, names=P.LEADS, units="mV"):
    sig = np.random.default_rng(0).normal(0, 0.3, (n, len(names)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfdb.wrsamp("rec", fs=fs, units=[units] * len(names), sig_name=list(names),
                    p_signal=sig, fmt=["16"] * len(names), write_dir=str(tmp_path))
    return tmp_path / "rec", sig


def test_read_signal_roundtrip(tmp_path):
    p, sig = _write(tmp_path)
    x = P.read_signal(p)
    assert x.shape == (1000, 12) and x.dtype == np.float32
    assert np.abs(x - sig).max() < 1e-2  # 16-bit quantisation


@pytest.mark.parametrize("kw", [dict(fs=500), dict(n=999), dict(units="uV"),
                                dict(names=P.LEADS[::-1])])
def test_read_signal_rejects(tmp_path, kw):
    p, _ = _write(tmp_path, **kw)
    with pytest.raises(ValueError):
        P.read_signal(p)


# ---------- data tests ----------

@pytest.fixture(scope="module")
def db(ptbxl_root):
    return P.load_database(ptbxl_root)


@pytest.fixture(scope="module")
def lab(db):
    return L.build_labels(db)


@pytest.mark.data
def test_scp_codes_known(ptbxl_root, db):
    scp = P.load_scp_statements(ptbxl_root)
    L.check_rhythm_codes(scp)
    used = {k for d in db["scp_codes"] for k in d}
    assert used <= set(scp.index)


@pytest.mark.data
def test_label_counts(lab):
    # Expected values recorded in Step 2 QC; a change means the data or rules changed.
    assert (~lab.has_rhythm).sum() == 769
    assert lab.af.sum() == 1514
    assert lab.B_AFLT.sum() == 73
    assert (lab.B_AFIB & lab.B_AFLT).sum() == 17
    assert lab.af_or_flutter.sum() == 1514 + 73 - 17
    assert lab.task_a.value_counts().sum() == len(lab) - 769
    assert lab.report_mentions_af.sum() == 1532
    assert (lab.report_mentions_af != lab.af).sum() == 36


@pytest.mark.data
def test_label_invariants(lab):
    assert (lab.af == (lab.task_a == "AF")).all()
    assert (lab.af == lab.B_AFIB.astype(bool)).all()
    assert (lab.af <= lab.af_or_flutter).all()
    sr = lab.task_a == "SR"
    assert (lab.loc[sr, "rhythm_codes"] == "SR").all()
    assert ((lab.task_a_int == -1) == ~lab.has_rhythm).all()
    assert (L.task_b_matrix(lab).sum(axis=1) >= 1).all()


@pytest.mark.data
def test_signal_cache_matches_direct_read(ptbxl_root, db):
    x = P.load_signals(db, ptbxl_root)
    assert x.shape == (len(db), 1000, 12) and x.dtype == np.float32
    for eid in db.sample(25, random_state=1).index:
        i = db.index.get_loc(eid)
        np.testing.assert_array_equal(x[i], P.read_signal(ptbxl_root / db.loc[eid, "filename_lr"]))
    sub = db.sample(10, random_state=2)
    np.testing.assert_array_equal(P.load_signals(sub, ptbxl_root),
                                  x[[db.index.get_loc(e) for e in sub.index]])
