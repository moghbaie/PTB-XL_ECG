"""Label sets built from scp_codes.

Rules (decided 2026-12-05, see the plan's Section 0):

* A rhythm code counts as present whatever its likelihood. In PTB-XL, rhythm
  statements almost always carry likelihood 0.0, which means "not given",
  not "absent". This matches the Strodthoff et al. benchmark.
* Records with no rhythm code are excluded from Tasks A and B (label = missing),
  but kept in the table with has_rhythm = False.

Task A (3-class, single label):
    AF     - AFIB present (also when AFLT is present: AFIB wins)
    SR     - normal sinus: SR is the *only* rhythm code
    OTHER  - any other rhythm, including AFLT alone, sinus tachy/brady/arrhythmia,
             SR plus ectopy (BIGU/TRIGU), pacing
Secondary endpoint: af_or_flutter = AFIB or AFLT (clinically, anticoagulation
treats both alike), reported as an extra row in Table 1.

Task B: multi-label over the 12 rhythm statements in scp_statements.csv.
"""
from __future__ import annotations

import pandas as pd

RHYTHM_CODES = ["SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
                "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU"]
TASK_A_CLASSES = ["SR", "AF", "OTHER"]  # integer label = position
AF_REPORT_RE = r"vorhofflimmern|förmaksflimmer|fibrill|\bafib\b|atrial fib"


def check_rhythm_codes(scp: pd.DataFrame) -> None:
    """Fail loudly if scp_statements.csv disagrees with RHYTHM_CODES."""
    found = set(scp.index[scp["rhythm"] == 1])
    if found != set(RHYTHM_CODES):
        raise ValueError(f"rhythm codes differ: extra {found - set(RHYTHM_CODES)}, "
                         f"missing {set(RHYTHM_CODES) - found}")


def rhythm_set(scp_codes: dict[str, float]) -> frozenset[str]:
    return frozenset(k for k in scp_codes if k in RHYTHM_CODES)


def task_a_label(rhythms: frozenset[str]) -> str | None:
    if not rhythms:
        return None
    if "AFIB" in rhythms:
        return "AF"
    if rhythms == {"SR"}:
        return "SR"
    return "OTHER"


def build_labels(db: pd.DataFrame) -> pd.DataFrame:
    """One row per ecg_id: Task A, secondary AF endpoints and Task B multi-hot."""
    rh = db["scp_codes"].map(rhythm_set)
    out = pd.DataFrame(index=db.index)
    out["patient_id"] = db["patient_id"]
    out["strat_fold"] = db["strat_fold"]
    out["has_rhythm"] = rh.map(bool)
    out["rhythm_codes"] = rh.map(lambda s: "+".join(sorted(s)))
    out["task_a"] = pd.Categorical(rh.map(task_a_label), categories=TASK_A_CLASSES)
    out["task_a_int"] = out["task_a"].cat.codes.astype("int8")  # -1 = excluded
    out["af"] = rh.map(lambda s: "AFIB" in s)
    out["af_or_flutter"] = rh.map(lambda s: bool({"AFIB", "AFLT"} & s))
    for c in RHYTHM_CODES:
        # int64, not int8: matrix products (co-occurrence) would overflow int8.
        out[f"B_{c}"] = rh.map(lambda s, c=c: c in s).astype("int64")
    if "report" in db:
        # Free-text AF mention (DE/EN/SV). Not used as a label: flags label noise
        # for error analysis, e.g. Swedish "förmaksflimmer" reports with no AFIB code.
        out["report_mentions_af"] = db["report"].str.lower().str.contains(AF_REPORT_RE, regex=True)
    return out


def task_b_matrix(labels: pd.DataFrame, only_labelled: bool = True) -> pd.DataFrame:
    m = labels[[f"B_{c}" for c in RHYTHM_CODES]]
    return m[labels["has_rhythm"]] if only_labelled else m
