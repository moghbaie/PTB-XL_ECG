"""Builds notebooks/02_labels_qc.ipynb. Run from repo root."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    md("""# Step 2 QC: loader and labels

**Question for this step:** are the labels built the way we decided, and is every signal usable?

Label rules (agreed 2026-12-05):
- A rhythm code counts as present at any likelihood (PTB-XL rhythm codes almost always carry 0.0 = "not given").
- **Task A:** `AF` = AFIB present (AFIB wins over AFLT) · `SR` = SR is the only rhythm code · `OTHER` = everything else, including AFLT alone.
- **Secondary endpoint:** `af_or_flutter` = AFIB or AFLT.
- **Task B:** multi-hot over the 12 rhythm codes.
- Records with no rhythm code are excluded from A and B but kept with `has_rhythm = False`.

Outputs: `results/qc/step02_*`, `results/figures/step02_*`, and `data/processed/labels.parquet`."""),
    code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from collections import Counter
from ecg.data import ptbxl as P, labels as L

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
QC, FIG, PROC = ROOT / "results/qc", ROOT / "results/figures", ROOT / "data/processed"
for d in (QC, FIG, PROC): d.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 40, "display.width", 200)
checks = {}

db = P.load_database()
scp = P.load_scp_statements()
L.check_rhythm_codes(scp)
lab = L.build_labels(db)
lab.to_parquet(PROC / "labels.parquet")
print(lab.shape); lab.head()"""),
    md("## 1. Why likelihood is ignored for rhythm codes"),
    code("""lk = Counter(v for d in db.scp_codes for k, v in d.items() if k in L.RHYTHM_CODES)
display(pd.Series(lk, name="n rhythm-code entries").rename_axis("likelihood").to_frame())
checks["all scp codes known"] = {k for d in db.scp_codes for k in d} <= set(scp.index)"""),
    md("## 2. Task A: counts overall and per fold\nFold 9 = validation, fold 10 = test."),
    code("""ta = pd.crosstab(lab.task_a, lab.strat_fold, margins=True, dropna=False)
ta.to_csv(QC / "step02_task_a_by_fold.csv"); display(ta)
sec = pd.DataFrame({
    "AF (AFIB)": lab.groupby("strat_fold").af.sum(),
    "AF or flutter": lab.groupby("strat_fold").af_or_flutter.sum(),
    "AFLT": lab.groupby("strat_fold").B_AFLT.sum(),
    "excluded (no rhythm code)": (~lab.has_rhythm).groupby(lab.strat_fold).sum(),
}).T
sec["total"] = sec.sum(axis=1); display(sec)
checks["AF test fold >= 100"] = int(lab[lab.strat_fold == 10].af.sum()) >= 100"""),
    md("Patient level: AF events are clustered within patients, which is why we bootstrap by patient later."),
    code("""pt = lab[lab.has_rhythm].groupby("patient_id").agg(n=("af", "size"), af=("af", "any"),
                                                   classes=("task_a", lambda s: s.nunique()))
print("patients with >=1 AF record:", int(pt.af.sum()), "| AF records:", int(lab.af.sum()))
print("patients with >1 labelled record:", int((pt.n > 1).sum()),
      "| of those, with different Task A classes across records:", int((pt.classes > 1).sum()))"""),
    md("## 3. Task B: per-code counts per fold\nRare codes will have very few test positives; their per-class metrics will be noisy."),
    code("""B = L.task_b_matrix(lab)
tb = B.groupby(lab.loc[B.index, "strat_fold"]).sum().T
tb.index = tb.index.str[2:]; tb["total"] = tb.sum(axis=1)
tb = tb.sort_values("total", ascending=False)
tb.to_csv(QC / "step02_task_b_by_fold.csv"); display(tb)
rare = tb.index[tb[10] < 10].tolist()
print("codes with <10 positives in test fold 10:", rare)"""),
    code("""co = B.T.dot(B); co.index = co.columns = [c[2:] for c in co.columns]
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(np.log10(co.values + 1), cmap="viridis")
ax.set_xticks(range(12), co.columns, rotation=90); ax.set_yticks(range(12), co.index)
for i in range(12):
    for j in range(12):
        if co.values[i, j]: ax.text(j, i, co.values[i, j], ha="center", va="center", fontsize=7,
                                    color="w" if np.log10(co.values[i, j] + 1) < 2.5 else "k")
ax.set_title("Rhythm code co-occurrence (diagonal = count)"); fig.colorbar(im, label="log10(n+1)")
fig.tight_layout(); fig.savefig(FIG / "step02_cooccurrence.png", dpi=120); plt.show()"""),
    md("Multi-code combinations, and how Task A resolves each:"),
    code("""combos = lab[lab.rhythm_codes.str.contains("[+]", regex=True)].groupby("rhythm_codes").task_a.agg(["size", "first"])
combos.columns = ["n", "task_a"]; display(combos.sort_values("n", ascending=False))
checks["AFIB+AFLT -> AF"] = bool((lab[lab.B_AFIB.astype(bool) & lab.B_AFLT.astype(bool)].task_a == "AF").all())
checks["AFLT alone -> OTHER"] = bool((lab[lab.rhythm_codes == "AFLT"].task_a == "OTHER").all())"""),
    md("## 4. Excluded records (no rhythm code)"),
    code("""ex = db.loc[~lab.has_rhythm]
print(len(ex), "records;", ex.patient_id.nunique(), "patients")
display(pd.Series(Counter(k for d in ex.scp_codes for k in d)).sort_values(ascending=False).head(10).to_frame("n"))
display(ex[["report", "scp_codes"]].head(5))"""),
    md("""## 4b. Label noise: does the free-text report mention AF?
`report_mentions_af` matches *vorhofflimmern* (DE), *förmaksflimmer* (SV), *fibrill*, *afib*, *atrial fib*.
It is **not** used as a label. It flags records to look at in the error analysis.
(Reports store umlauts uppercase inside lowercase text, e.g. `fÖrmaksflimmer`; that's how the dataset is, not an encoding bug.)"""),
    code("""noise = pd.crosstab(lab.report_mentions_af.rename("report mentions AF"),
                    lab.task_a.astype(object).fillna("EXCLUDED"), margins=True)
noise.to_csv(QC / "step02_report_af_vs_label.csv"); display(noise)
disagree = lab[lab.report_mentions_af != lab.af].join(db[["report"]])
disagree[["task_a", "rhythm_codes", "strat_fold", "report"]].to_csv(QC / "step02_af_report_disagreements.csv")
print(len(disagree), "records where report and AF label disagree; in test fold 10:",
      int((disagree.strat_fold == 10).sum()))
display(disagree[["task_a", "rhythm_codes", "strat_fold", "report"]].head(20))"""),
    md("## 5. Signal QC on all 21,799 records (from the cache)"),
    code("""X = P.load_signals(db)
stats = pd.DataFrame({
    "n_nan": np.isnan(X).sum(axis=(1, 2)),
    "n_flat_leads": (X.std(axis=1) < 1e-3).sum(axis=1),
    "max_abs_mv": np.abs(X).max(axis=(1, 2)),
}, index=db.index)
stats.to_csv(QC / "step02_signal_stats.csv")
display(stats.describe().T)
print("records with NaN:", int((stats.n_nan > 0).sum()))
print("records with >=1 flat lead (std < 1 µV):", int((stats.n_flat_leads > 0).sum()))
print("records with |x| > 10 mV:", int((stats.max_abs_mv > 10).sum()))
checks["no NaN in any signal"] = bool((stats.n_nan == 0).all())"""),
    code("""flat = stats[stats.n_flat_leads > 0].join(db[["electrodes_problems", "static_noise", "report"]])
display(flat.head(15))"""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].hist(stats.max_abs_mv, bins=100, log=True); ax[0].set_title("max |amplitude| per record (mV)")
lead_sd = pd.DataFrame(X.std(axis=1), columns=P.LEADS)
ax[1].boxplot(lead_sd.values, showfliers=False); ax[1].set_xticks(range(1, 13), P.LEADS)
ax[1].set_title("per-record std by lead (mV)")
fig.tight_layout(); fig.savefig(FIG / "step02_signal_stats.png", dpi=120); plt.show()"""),
    md("## 6. Do the labels look right? Lead II for one random record per case\nExpect: AF = irregular RR, no clear P waves · AFLT = sawtooth flutter waves, often regular · SR = regular with P waves."),
    code("""cases = {"SR": lab.task_a == "SR", "AF": lab.task_a == "AF", "AFLT only": lab.rhythm_codes == "AFLT",
         "AFIB+AFLT": lab.rhythm_codes == "AFIB+AFLT", "SR+BIGU": lab.rhythm_codes == "BIGU+SR",
         "STACH": lab.rhythm_codes == "STACH", "PACE": lab.rhythm_codes == "PACE"}
t = np.arange(1000) / 100
fig, axes = plt.subplots(len(cases), 1, figsize=(13, 2 * len(cases)), sharex=True)
for a, (name, m) in zip(axes, cases.items()):
    eid = lab[m].sample(1, random_state=0).index[0]
    a.plot(t, X[db.index.get_loc(eid), :, 1], lw=0.8)
    a.set_title(f"{name}  |  ecg_id {eid}  |  {db.loc[eid, 'report'][:70]}", fontsize=9, loc="left")
axes[-1].set_xlabel("seconds"); fig.tight_layout()
fig.savefig(FIG / "step02_label_examples.png", dpi=110); plt.show()"""),
    md("## Summary"),
    code("""checks["Task A counts sum = labelled records"] = int(lab.task_a.notna().sum()) == int(lab.has_rhythm.sum())
checks["af == task_a AF"] = bool((lab.af == (lab.task_a == "AF")).all())
checks["SR means SR only"] = bool((lab[lab.task_a == "SR"].rhythm_codes == "SR").all())
res = pd.Series(checks, name="pass").to_frame(); res.to_csv(QC / "step02_checks.csv"); display(res)
print("ALL PASS" if res["pass"].all() else "FAILURES: " + ", ".join(res.index[~res["pass"]]))"""),
]
nb.metadata["kernelspec"] = {"name": "ptbxl", "display_name": "Python (ptbxl)", "language": "python"}
nbf.write(nb, "notebooks/02_labels_qc.ipynb")
print("wrote notebooks/02_labels_qc.ipynb")
