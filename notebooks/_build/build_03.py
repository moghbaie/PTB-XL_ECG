"""Builds notebooks/03_splits_qc.ipynb. Run from repo root."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    md("""# Step 3 QC: splits

**Question for this step:** is the honest split truly patient-disjoint, do the two leaky splits leak the way we intend, and is everything reproducible from a seed?

| Split | Unit shuffled | Purpose |
|---|---|---|
| `patient` | official folds (1–8 / 9 / 10) | every reported number |
| `record_seed0` | records, ignoring patients; stratified on Task A to the same sizes | measures patient leakage |
| `crop_seed0` | 2.5 s crops (4 per record) | measures within-recording leakage |

Inputs: `data/processed/splits/*.parquet` and `results/splits_manifest.json` from `scripts/make_splits.py`."""),
    code("""from pathlib import Path
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from ecg.data import ptbxl as P, labels as L, splits as S

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
QC, FIG, SPL = ROOT / "results/qc", ROOT / "results/figures", ROOT / "data/processed/splits"
pd.set_option("display.max_columns", 40, "display.width", 200)
checks = {}
db = P.load_database(); lab = L.build_labels(db)
man = json.loads((ROOT / "results/splits_manifest.json").read_text())
sp = {"patient": pd.read_parquet(SPL / "patient.parquet")["split"],
      "record": pd.read_parquet(SPL / "record_seed0.parquet")["split"],
      "crop": pd.read_parquet(SPL / "crop_seed0.parquet")}
display(sp["crop"].head())"""),
    md("## 1. Reproducibility: rebuild from the seed and compare fingerprints"),
    code("""rebuilt = {"patient": S.patient_split(db), "record": S.record_random_split(db, lab.task_a, 0),
           "crop": S.crop_random_split(db, 0)}
names = {"patient": "patient", "record": "record_seed0", "crop": "crop_seed0"}
fp = pd.DataFrame({k: {"manifest": man["splits"][names[k]]["sha256"][:16],
                       "saved file": S.fingerprint(sp[k])[:16],
                       "rebuilt": S.fingerprint(rebuilt[k])[:16]} for k in sp}).T
fp["match"] = (fp.nunique(axis=1) == 1); display(fp)
checks["splits reproducible from seed"] = bool(fp["match"].all())
checks["different seed -> different split"] = S.fingerprint(S.record_random_split(db, lab.task_a, 1)) != fp.loc["record", "rebuilt"]"""),
    md("## 2. Sizes and Task A balance per split\nThe record split is stratified to the exact same per-class counts as the patient split, so any metric difference later comes from patient grouping alone."),
    code("""ta = lab.task_a.astype(object).fillna("excluded")
bal = pd.concat({k: pd.crosstab(ta, sp[k]) for k in ("patient", "record")}, axis=1)[
    [(k, s) for k in ("patient", "record") for s in S.SPLITS]]
bal.to_csv(QC / "step03_task_a_balance.csv"); display(bal)
checks["record split matches patient split class counts"] = bool((bal["patient"] == bal["record"]).all().all())
c = sp["crop"].merge(ta.rename("task_a"), left_on="ecg_id", right_index=True)
display(pd.crosstab(c.task_a, c.split)[list(S.SPLITS)].rename_axis("crop split: n crops"))"""),
    md("## 3. Patient overlap between splits\nNumber of patients that appear in both splits of each pair. Must be 0 everywhere for `patient`."),
    code("""def pair_overlap(split, unit_col=None):
    pats = {s: set(db.patient_id.loc[split.index[split == s]]) for s in S.SPLITS} if unit_col is None else \\
           {s: set(db.patient_id.loc[split.loc[split.split == s, "ecg_id"].unique()]) for s in S.SPLITS}
    return {f"{a}∩{b}": len(pats[a] & pats[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
ov = pd.DataFrame({"patient": pair_overlap(sp["patient"]), "record": pair_overlap(sp["record"]),
                   "crop": pair_overlap(sp["crop"], "ecg_id")}).T
ov.to_csv(QC / "step03_patient_overlap.csv"); display(ov)
checks["patient split: 0 shared patients"] = int(ov.loc["patient"].sum()) == 0"""),
    md("## 4. Leakage summary"),
    code("""leak = pd.DataFrame({k: man["splits"][names[k]]["leakage"] for k in sp}).T.round(2)
leak.to_csv(QC / "step03_leakage.csv"); display(leak)
checks["record split leaks patients"] = leak.loc["record", "pct_test_records_patient_in_train"] > 0
checks["crop split leaks recordings (>90% of test crops)"] = leak.loc["crop", "pct_test_crops_recording_in_train"] > 90"""),
    md("""### All paired seeds used in Phase 4 (split seed k ↔ training seed k)"""),
    code("""rows = []
for name, v in man["splits"].items():
    r = {"split": name, **v["counts"], **{k: round(x, 2) for k, x in v["leakage"].items()}}
    if name.startswith("record"):
        rr = pd.read_parquet(SPL / f"{name}.parquet")["split"]; tr = rr.index[rr == "train"]
        t = lab.loc[rr.index[rr == "test"]]
        r["pct_test_AF_with_AF_patient_in_train"] = round(100 * t[t.af].patient_id.isin(
            set(db.patient_id.loc[tr[lab.loc[tr, "af"].to_numpy()]])).mean(), 1)
    rows.append(r)
all_seeds = pd.DataFrame(rows).set_index("split"); all_seeds.to_csv(QC / "step03_leakage_all_seeds.csv")
display(all_seeds)
checks["manifest has seeds 0,1,2 for record and crop"] = {f"{k}_seed{s}" for k in ("record", "crop") for s in (0, 1, 2)} <= set(man["splits"])"""),
    md("""### Does the patient leakage touch AF?
Leakage only inflates AF scores if a test AF record has a *training* record from the same patient, ideally also AF (the model may memorise the patient's morphology). Rows: test records of each class under the record split."""),
    code("""rs = sp["record"]
train_ids = rs.index[rs == "train"]
pat_train_any = set(db.patient_id.loc[train_ids])
pat_train_af = set(db.patient_id.loc[train_ids[lab.loc[train_ids, "af"].to_numpy()]])
test = lab.loc[rs.index[rs == "test"]]
af_leak = pd.DataFrame({
    "n test records": test.groupby(ta.loc[test.index]).size(),
    "% patient has any train record": test.patient_id.isin(pat_train_any).groupby(ta.loc[test.index]).mean() * 100,
    "% patient has an AF train record": test.patient_id.isin(pat_train_af).groupby(ta.loc[test.index]).mean() * 100,
}).round(1)
af_leak.to_csv(QC / "step03_af_leakage.csv"); display(af_leak)"""),
    md("### Is seed 0 typical? Patient leakage of the record split over 20 seeds"),
    code("""seeds = range(20)
rows = []
for s_ in seeds:
    r = S.record_random_split(db, lab.task_a, s_); t = lab.loc[r.index[r == "test"]]
    tr = r.index[r == "train"]
    rows.append({"seed": s_, "% test records leaked": S.leakage_report(r, db.patient_id)["pct_test_records_patient_in_train"],
                 "% test AF leaked (AF in train)": 100 * t[t.af].patient_id.isin(set(db.patient_id.loc[tr[lab.loc[tr, 'af'].to_numpy()]])).mean()})
seed_df = pd.DataFrame(rows).set_index("seed"); seed_df.to_csv(QC / "step03_seed_stability.csv")
display(seed_df.describe().T.round(2))"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
vals = [leak.loc[k, "pct_test_records_patient_in_train"] for k in sp]
ax[0].bar(["patient\\n(folds)", "record\\nrandom", "crop\\nrandom"], vals, color=["#3a7", "#e93", "#d44"])
for i, v in enumerate(vals): ax[0].text(i, v + 1, f"{v:.1f}%", ha="center")
ax[0].set_ylabel("% test records whose patient\\nis in train"); ax[0].set_ylim(0, 110)
ax[0].set_title("How much of the test set is 'seen'")
ax[1].hist(seed_df.iloc[:, 0], bins=10, alpha=.7, label="all test records")
ax[1].hist(seed_df.iloc[:, 1], bins=10, alpha=.7, label="AF test records (AF in train)")
ax[1].set_xlabel("% leaked"); ax[1].set_title("Record split, 20 seeds"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "step03_leakage.png", dpi=120); plt.show()"""),
    md("## 5. Crop split detail: how a recording's 4 crops are spread"),
    code("""per_rec = sp["crop"].pivot_table(index="ecg_id", columns="split", values="start", aggfunc="count", fill_value=0)
has_test = per_rec[per_rec.get("test", 0) > 0]
print(len(has_test), "recordings contribute >= 1 test crop")
display(has_test["train"].value_counts().sort_index().rename_axis("train crops from same recording").to_frame("n recordings"))"""),
    md("## 6. Patient split: are the demographics balanced?"),
    code("""ps = sp["patient"]
demo = db.groupby(ps).agg(n=("age", "size"), patients=("patient_id", "nunique"), age_median=("age", "median"),
                          pct_male=("sex", lambda s: 100 * (s == 0).mean()),
                          pct_human_report=("initial_autogenerated_report", lambda s: 100 * (~s).mean()),
                          pct_validated=("validated_by_human", lambda s: 100 * s.mean())).loc[list(S.SPLITS)].round(1)
demo.to_csv(QC / "step03_patient_split_demographics.csv"); display(demo)
print("note: PTB-XL sex coding is 0 = male, 1 = female (per the dataset paper)")"""),
    md("## Summary"),
    code("""res = pd.Series(checks, name="pass").to_frame(); res.to_csv(QC / "step03_checks.csv"); display(res)
print("ALL PASS" if res["pass"].all() else "FAILURES: " + ", ".join(res.index[~res["pass"]]))"""),
]
nb.metadata["kernelspec"] = {"name": "ptbxl", "display_name": "Python (ptbxl)", "language": "python"}
nbf.write(nb, "notebooks/03_splits_qc.ipynb")
print("wrote notebooks/03_splits_qc.ipynb")
