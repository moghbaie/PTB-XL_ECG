"""Parse PTB-XL's free-text signal-quality fields into structured flags.

The four fields (baseline_drift, static_noise, burst_noise, electrodes_problems)
are technician notes, e.g. ", I-AVF,", " , alles, noisy recording,", "V1???",
"leicht,  ,", "Elektroden vertauscht???". The parser handles:

* single leads, comma lists and ranges in standard lead order ("I-AVF", "V4-V6")
* "alles" (German: all leads) and "noisy recording" (leads unspecified -> all)
* severity words leicht / mittel / stark (light / medium / strong)
* "???" uncertainty marks
* known phrases ("Kontaktprobleme <lead>", "Elektroden vertauscht")
* messy notation found in v1.0.3: "I - AVF", "I --AVL", "AVL.AVF", "V5;V6",
  "V1V6", shorthand ranges "v1-6", digit lists "V5,6" / "V1,3,4,6", reversed
  ranges "avl-iii", typos "I-ALF" (AVF) and "V!" (V1), "alle"/"alle Abl."
* filler words ("noise", "drift", "stufen" = steps): flagged, leads unspecified
* notes typed into the wrong field ("pace", "ja", "3ES"): `misfiled`, not noise

Anything else is returned in `unparsed` and the field still counts as present
(leads unspecified), so a test can pin the short list of what is not understood.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QUALITY_FIELDS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]
SEVERITY = {"leicht": "light", "mittel": "medium", "stark": "strong", "starke": "strong"}
FILLER = {"noise", "drift", "stufen", "stufe", "napf", "abl"}  # flagged, leads unspecified
MISFILED = {"pace", "ja", "3es"}                      # belongs to another field
TYPOS = {"ALF": "AVF", "V!": "V1"}
_LEAD_RE = re.compile(r"^(?:I|II|III|AVR|AVL|AVF|V[1-6])$")


@dataclass
class Parsed:
    present: bool = False
    leads: set[str] = field(default_factory=set)
    all_leads: bool = False
    severity: str | None = None
    uncertain: bool = False
    unspecified_leads: bool = False
    misfiled: bool = False
    electrodes_swapped: bool = False
    unparsed: list[str] = field(default_factory=list)


def _expand(token: str) -> list[str] | None:
    """'II-AVF' -> [II..AVF]; 'V1-6' -> [V1..V6]; 'AVL-III' -> [III..AVL]; 'V3' -> [V3]."""
    parts = [TYPOS.get(p.strip(), p.strip()) for p in token.split("-")]
    if len(parts) == 2 and parts[0].startswith("V") and parts[1].isdigit():
        parts[1] = "V" + parts[1]
    if len(parts) == 1 and _LEAD_RE.match(parts[0]):
        return [parts[0]]
    if len(parts) == 2 and all(_LEAD_RE.match(p) for p in parts):
        a, b = sorted((LEADS.index(parts[0]), LEADS.index(parts[1])))
        return LEADS[a:b + 1]
    return None


def _normalise(text: str) -> str:
    s = re.sub(r"\s*-+\s*", "-", text)          # "I - AVF", "I --AVL" -> "I-AVF"
    s = re.sub(r"[.;]", ",", s)                   # "AVL.AVF", "V5;V6"
    s = re.sub(r"(?i)(v[1-6])(?=v[1-6])", lambda m: m.group(1) + ",", s)  # "V1V6" -> "V1,V6"
    s = re.sub(r"!", "", s)                       # "stark!", "V!" handled via TYPOS first
    return s


def parse_field(text) -> Parsed:
    out = Parsed()
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return out
    s = str(text)
    if "?" in s:
        out.uncertain = True
        s = s.replace("?", "")
    low = s.lower()
    if "vertauscht" in low:  # "Elektroden vertauscht" = electrodes swapped
        out.electrodes_swapped = out.present = True
        low = low.replace("elektroden vertauscht", "")
    if "noisy recording" in low:
        out.all_leads = out.present = True
        low = low.replace("noisy recording", "")
    low = low.replace("kontaktprobleme", "")  # "contact problems <lead>": keep the lead
    low = low.replace("v!", "v1")                # typo for V1
    last_chest = False
    for raw in re.split(r"[,\s]+", _normalise(low)):
        tok = raw.strip().upper()
        if not tok:
            continue
        if tok in ("ALLES", "ALLE"):
            out.all_leads = out.present = True
        elif tok.lower() in SEVERITY:
            out.severity = SEVERITY[tok.lower()]
            out.present = True
        elif tok.lower() in FILLER:
            out.unspecified_leads = out.present = True
        elif tok.lower() in MISFILED:
            out.misfiled = True
        elif tok.isdigit() and last_chest and 1 <= int(tok) <= 6:
            out.leads.add(f"V{tok}")           # "V5,6" -> V5, V6
            out.present = True
        elif (leads := _expand(tok)) is not None:
            out.leads.update(leads)
            out.present = True
            last_chest = leads[-1].startswith("V")
            continue
        else:
            out.unparsed.append(raw.strip())
            out.unspecified_leads = out.present = True
        last_chest = last_chest and tok.isdigit()
    if out.all_leads:
        out.leads = set(LEADS)
    return out


def quality_table(db: pd.DataFrame) -> pd.DataFrame:
    """One row per ecg_id with structured quality flags.

    quality_group: "clean" if none of the four fields is present, else "noisy".
    A severity word or "???" alone (no leads) still counts as present: a
    technician flagged the record.
    """
    out = pd.DataFrame(index=db.index)
    unparsed = pd.Series([[] for _ in range(len(db))], index=db.index, dtype=object)
    for f in QUALITY_FIELDS:
        p = db[f].map(parse_field)
        out[f"{f}_present"] = p.map(lambda x: x.present or x.uncertain)
        out[f"{f}_n_leads"] = p.map(lambda x: len(x.leads)).astype("int64")
        out[f"{f}_all_leads"] = p.map(lambda x: x.all_leads)
        out[f"{f}_misfiled"] = p.map(lambda x: x.misfiled)
        if f == "static_noise":
            out["static_noise_severity"] = p.map(lambda x: x.severity)
        if f == "electrodes_problems":
            out["electrodes_swapped"] = p.map(lambda x: x.electrodes_swapped)
        unparsed = unparsed + p.map(lambda x, f=f: [f"{f}:{u}" for u in x.unparsed])
    present = out[[f"{f}_present" for f in QUALITY_FIELDS]]
    out["n_quality_issues"] = present.sum(axis=1).astype("int64")
    out["quality_group"] = pd.Categorical(
        present.any(axis=1).map({False: "clean", True: "noisy"}), categories=["clean", "noisy"])
    out["pacemaker_flag"] = db["pacemaker"].fillna("").str.lower().str.startswith(("ja", "pace"))
    out["extra_beats_flag"] = db["extra_beats"].notna()
    out["unparsed"] = unparsed
    return out
