import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("""# Step 1 QC: download integrity and first look at the data

**Question for this step:** did we get *all* of PTB-XL v1.0.3 (100 Hz) and PTB-XL+ v1.0.1, uncorrupted, and can we read it?

Checks, each with a pass/fail at the end:
1. SHA-256 of every file vs. PhysioNet's `SHA256SUMS.txt` (records500 skipped on purpose)
2. No missing / unexpected files
3. Record and patient counts match the published numbers (21,799 / 18,869)
4. Every database row has its 100 Hz `.hea` + `.dat`; `RECORDS` agrees with the database
5. A random sample of 500 signals loads as 1000×12 at 100 Hz, in mV, with standard lead names and no NaNs
6. First look at `ptbxl_database.csv` and `scp_statements.csv` (columns, types, missingness)

Outputs go to `results/qc/step01_*` and `results/figures/step01_*`."""),
    code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
from ecg.data import validate_download as vd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PTBXL, PLUS = ROOT / "data/ptb-xl", ROOT / "data/ptb-xl-plus"
QC, FIG = ROOT / "results/qc", ROOT / "results/figures"
QC.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 40, "display.width", 200)
checks = {}  # name -> bool, summarised at the end"""),
    md("## 1–2. Checksums and completeness"),
    code("""cs_ptbxl = vd.verify_checksums(PTBXL, exclude_prefixes=("records500/",))
cs_plus = vd.verify_checksums(PLUS)
summary = pd.DataFrame({
    "ptb-xl (100 Hz)": cs_ptbxl["status"].value_counts(),
    "ptb-xl-plus": cs_plus["status"].value_counts(),
}).fillna(0).astype(int)
display(summary)
extra = {"ptb-xl": vd.unexpected_files(PTBXL, cs_ptbxl), "ptb-xl-plus": vd.unexpected_files(PLUS, cs_plus)}
print("unexpected files:", {k: len(v) for k, v in extra.items()})
pd.concat([cs_ptbxl.assign(dataset="ptb-xl"), cs_plus.assign(dataset="ptb-xl-plus")]).to_csv(QC / "step01_checksums.csv", index=False)
checks["ptb-xl checksums all ok"] = bool((cs_ptbxl.status == "ok").all())
checks["ptb-xl-plus checksums all ok"] = bool((cs_plus.status == "ok").all())
checks["no unexpected files"] = not any(extra.values())"""),
    md("PTB-XL+ file layout (what we will use for baselines in Phase 2):"),
    code("""plus_files = cs_plus.assign(size_mb=cs_plus.file.map(lambda f: (PLUS / f).stat().st_size / 1e6))
display(plus_files[["file", "size_mb", "status"]].sort_values("file").reset_index(drop=True))"""),
    md("## 3–4. Counts and record inventory"),
    code("""db = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
inv = vd.record_inventory(PTBXL)
rec = vd.records_file_matches_db(PTBXL)
counts = pd.Series({
    "records": len(db), "expected records": vd.EXPECTED_N_RECORDS,
    "patients": db.patient_id.nunique(), "expected patients": vd.EXPECTED_N_PATIENTS,
    "missing .hea": int((~inv.hea_exists).sum()), "missing .dat": int((~inv.dat_exists).sum()),
    "RECORDS (100 Hz) entries": rec["n_records_file_100hz"],
})
display(counts.to_frame("value"))
checks["record count = 21,799"] = len(db) == vd.EXPECTED_N_RECORDS
checks["patient count = 18,869"] = db.patient_id.nunique() == vd.EXPECTED_N_PATIENTS
checks["ecg_id unique"] = bool(db.index.is_unique)
checks["all 100 Hz files present"] = bool(inv.hea_exists.all() and inv.dat_exists.all())
checks["RECORDS matches database"] = rec["match"]"""),
    md("## 5. Signal sample (500 random records, seed 0)"),
    code("""sig_qc = vd.check_signal_sample(PTBXL, n=500, seed=0)
sig_qc.to_csv(QC / "step01_signal_sample.csv")
display(sig_qc.head())
display(sig_qc[["min_mv", "max_mv", "n_flat_leads"]].describe().T)
print("shapes:", sig_qc["shape"].value_counts().to_dict())
print("fs:", sig_qc.fs.value_counts().to_dict(), "| units:", sig_qc.units.value_counts().to_dict())
print("records with >=1 flat lead:", int((sig_qc.n_flat_leads > 0).sum()))
checks["sample shape 1000x12"] = bool((sig_qc["shape"] == (1000, 12)).all())
checks["sample fs = 100"] = bool((sig_qc.fs == 100).all())
checks["sample lead names standard"] = bool(sig_qc.leads_ok.all())
checks["sample no NaN"] = bool((sig_qc.n_nan == 0).all())
checks["sample units mV"] = bool((sig_qc.units == "mV").all())"""),
    md("Amplitude range across the sample. Values far beyond ±10 mV would suggest a units or scaling problem."),
    code("""fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].hist(sig_qc.min_mv, bins=40); ax[0].set_title("per-record min (mV)")
ax[1].hist(sig_qc.max_mv, bins=40); ax[1].set_title("per-record max (mV)")
fig.tight_layout(); fig.savefig(FIG / "step01_amplitude_ranges.png", dpi=120); plt.show()"""),
    md("One example ECG, to check it looks like an ECG (lead order, polarity, scale):"),
    code("""ex_id = int(db.index[0])
sig, fields = wfdb.rdsamp(str(PTBXL / db.loc[ex_id, "filename_lr"]))
t = np.arange(sig.shape[0]) / fields["fs"]
fig, axes = plt.subplots(12, 1, figsize=(12, 14), sharex=True)
for i, a in enumerate(axes):
    a.plot(t, sig[:, i], lw=0.8); a.set_ylabel(fields["sig_name"][i], rotation=0, labelpad=20)
axes[-1].set_xlabel("seconds")
fig.suptitle(f"ecg_id {ex_id}  |  scp_codes {db.loc[ex_id, 'scp_codes']}  |  report: {db.loc[ex_id, 'report'][:60]}")
fig.tight_layout(); fig.savefig(FIG / "step01_example_ecg.png", dpi=110); plt.show()"""),
    md("## 6. First look at the metadata"),
    code("""print(db.shape); display(db.head(3))"""),
    code("""overview = pd.DataFrame({
    "dtype": db.dtypes.astype(str),
    "n_missing": db.isna().sum(),
    "pct_missing": (db.isna().mean() * 100).round(1),
    "n_unique": db.nunique(),
    "example": db.iloc[0],
})
overview.to_csv(QC / "step01_database_columns.csv")
overview"""),
    code("""scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
print(scp.shape, "| rhythm statements:", int(scp.rhythm.fillna(0).sum()))
display(scp[scp.rhythm == 1][["description", "rhythm"]])"""),
    md("Key fields for later steps (counts only; full EDA is Step 4):"),
    code("""print("strat_fold counts:"); display(db.strat_fold.value_counts().sort_index().to_frame().T)
print("initial_autogenerated_report:", db.initial_autogenerated_report.value_counts().to_dict())
print("validated_by_human:", db.validated_by_human.value_counts().to_dict())"""),
    md("## Summary"),
    code("""res = pd.Series(checks, name="pass").to_frame()
res.to_csv(QC / "step01_checks.csv")
display(res)
print("ALL PASS" if res["pass"].all() else "FAILURES: " + ", ".join(res.index[~res["pass"]]))"""),
]
nb.metadata["kernelspec"] = {"name": "ptbxl", "display_name": "Python (ptbxl)", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
