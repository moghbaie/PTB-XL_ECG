"""Builds notebooks/04_eda.ipynb. Run from repo root."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    md("""# Step 4: Exploratory data analysis (Phase 1 EDA)

Plan items covered: class counts per fold Â· age/sex distributions Â· signal-quality fields
(`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`) Â· number of human-written
reports in folds 9â€“10. Plus follow-ups from earlier QC: the 25 records above 10 mV, the pacemaker
field vs. the PACE code, the recording-date range, and report languages.

Data validation in this step: the free-text quality fields are parsed by `ecg.data.quality`
(tested in `tests/test_step04_quality.py`; only 9 genuinely ambiguous tokens remain unparsed, and
those records still count as noisy). Ages coded 300 (= over 89, privacy) are set to 90 with a flag.

Colours are fixed per class everywhere: **SR blue Â· AF orange Â· OTHER aqua**."""),
    code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from ecg.data import ptbxl as P, labels as L, splits as S, quality as Q
from ecg.viz import apply_style, CLASS_COLORS, SEQ_BLUE, SERIES
apply_style()
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
QC, FIG = ROOT / "results/qc", ROOT / "results/figures"
pd.set_option("display.max_columns", 40, "display.width", 200)
checks = {}

db = P.load_database(); lab = L.build_labels(db); q = Q.quality_table(db)
split = S.patient_split(db)
df = db.join(lab.drop(columns=["patient_id", "strat_fold"])).join(q)
df["split"] = split
CL = ["SR", "AF", "OTHER"]
print(df.shape)"""),
    md("## 1. Class counts per fold"),
    code("""ct = pd.crosstab(df.strat_fold, df.task_a)[CL]
fig, ax = plt.subplots(figsize=(10, 3.6))
x = np.arange(1, 11); w = 0.27
for i, c in enumerate(CL):
    b = ax.bar(x + (i - 1) * (w + 0.02), ct[c], w, color=CLASS_COLORS[c], label=c)
ax.set_yscale("log"); ax.set_ylim(10, 4000); ax.set_xticks(x, [f"{f}" + ("\\nval" if f == 9 else "\\ntest" if f == 10 else "") for f in x])
ax.set_xlabel("strat_fold"); ax.set_ylabel("records (log scale)")
for c in CL: ax.text(10 + (CL.index(c) - 1) * (w + 0.02), ct.loc[10, c] * 1.12, ct.loc[10, c], ha="center", fontsize=8)
ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15)); ax.set_title("Task A records per fold", pad=24)
fig.tight_layout(); fig.savefig(FIG / "step04_class_per_fold.png", dpi=130); plt.show()
display(ct.T)"""),
    md("## 2. Age and sex\nAges over 89 are coded 300 in PTB-XL; they appear here as 90 (\"90+\", n = 293). Sex: 0 = male, 1 = female."),
    code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
bins = np.arange(0, 95, 5)
for c in CL:
    a = df.loc[df.task_a == c, "age"]
    ax[0].hist(a, bins=bins, histtype="step", lw=2, density=True, color=CLASS_COLORS[c], label=f"{c} (median {a.median():.0f})")
ax[0].set_xlabel("age (90 = 90+)"); ax[0].set_ylabel("density"); ax[0].legend(); ax[0].set_title("Age by Task A class")
sx = pd.crosstab(df.task_a, df.sex.map({0: "male", 1: "female"}), normalize="index").loc[CL] * 100
ax[1].barh(CL, sx["male"], color=[CLASS_COLORS[c] for c in CL], height=0.5)
for i, c in enumerate(CL): ax[1].text(sx.loc[c, "male"] + 1, i, f"{sx.loc[c, 'male']:.0f}% male", va="center", fontsize=9)
ax[1].set_xlim(0, 100); ax[1].invert_yaxis(); ax[1].set_xlabel("% male"); ax[1].set_title("Sex by Task A class")
fig.tight_layout(); fig.savefig(FIG / "step04_age_sex.png", dpi=130); plt.show()
bands = pd.cut(df.age, [0, 40, 60, 75, 91], right=False, labels=["<40", "40-59", "60-74", "75+"])
ab = pd.crosstab([bands.rename("age band"), df.sex.map({0: "M", 1: "F"}).rename("sex")], df.task_a)[CL]
ab["AF in test fold"] = pd.crosstab([bands, df.sex.map({0: "M", 1: "F"})], df.task_a[df.strat_fold == 10])["AF"]
ab.to_csv(QC / "step04_age_sex_by_class.csv"); display(ab)
print("min AF test count in an age x sex cell:", int(ab["AF in test fold"].min()),
      "-> subgroup CIs (Phase 4 Table 3) will be wide for the smallest cells")
checks["no age > 90 after privacy-code fix"] = df.age.max() <= 90"""),
    md("## 3. Signal-quality fields\nPrevalence of each technician flag, overall and by class. `noisy` = any of the four fields present."),
    code("""fields = Q.QUALITY_FIELDS
prev = pd.DataFrame({c: [100 * df.loc[df.task_a == c, f + "_present"].mean() for f in fields] for c in CL}, index=fields)
prev["all records"] = [100 * df[f + "_present"].mean() for f in fields]
prev.loc["any (noisy)"] = [100 * (df.loc[df.task_a == c, "quality_group"] == "noisy").mean() for c in CL] + [100 * (df.quality_group == "noisy").mean()]
prev = prev.round(1); prev.to_csv(QC / "step04_quality_prevalence.csv"); display(prev)
fig, ax = plt.subplots(figsize=(9, 3.4))
y = np.arange(len(prev)); h = 0.26
for i, c in enumerate(CL):
    ax.barh(y + (i - 1) * (h + 0.02), prev[c], h, color=CLASS_COLORS[c], label=c)
ax.set_yticks(y, prev.index); ax.invert_yaxis(); ax.set_xlabel("% of records flagged"); ax.legend(loc="lower right")
ax.set_title("Signal-quality flags by Task A class")
fig.tight_layout(); fig.savefig(FIG / "step04_quality_by_class.png", dpi=130); plt.show()"""),
    code("""per_fold = df.groupby("strat_fold").quality_group.apply(lambda s: 100 * (s == "noisy").mean()).round(1)
print("% noisy per fold:", per_fold.to_dict())
af_q = pd.crosstab(df.loc[df.strat_fold == 10, "task_a"], df.loc[df.strat_fold == 10, "quality_group"])
print("test fold 10, class x quality group:"); display(af_q)
lead_counts = pd.DataFrame({f: [int(df[f + "_n_leads"].where(df[f + "_present"]).eq(n).sum()) for n in (1, 2, 3, 6, 12)] for f in fields},
                           index=["1 lead", "2", "3", "6", "12 (all)"])
print("number of leads affected (selected counts):"); display(lead_counts)
print("static_noise severity:", df.static_noise_severity.value_counts().to_dict())
print("electrodes_swapped:", int(df.electrodes_swapped.sum()), "| misfiled notes:",
      {f: int(df[f + '_misfiled'].sum()) for f in fields if df[f + '_misfiled'].any()})
checks["AF test records in both quality groups >= 20"] = bool((af_q.loc["AF"] >= 20).all())"""),
    md("## 4. Human-written reference reports (plan, Section 0.3)\n`human_report` = `initial_autogenerated_report == False`. Phase 5 uses these in folds 9â€“10."),
    code("""hr = df[df.strat_fold.isin([9, 10])]
tab = pd.crosstab([hr.strat_fold.rename("fold"), hr.human_report.rename("human-written")],
                  hr.validated_by_human.rename("validated_by_human"), margins=True)
display(tab)
hr_cls = pd.crosstab(hr.task_a.astype(object).fillna("excluded"), [hr.strat_fold, hr.human_report])
hr_cls.to_csv(QC / "step04_human_reports_folds9_10.csv"); display(hr_cls)
n_h = int(hr.human_report.sum()); n_h_af10 = int(((hr.strat_fold == 10) & hr.human_report & hr.af).sum())
print(f"human-written reports in folds 9-10: {n_h}  (fold 9: {int(hr[hr.strat_fold == 9].human_report.sum())}, "
      f"fold 10: {int(hr[hr.strat_fold == 10].human_report.sum())});  AF with human report in fold 10: {n_h_af10}")
checks["human reports in folds 9-10 >= 1000"] = n_h >= 1000"""),
    md("Report language (keyword heuristic, for Phase 5 translation planning):"),
    code("""def lang(r):
    r = r.lower()
    if any(k in r for k in ("fÃ–rmaks", "fÃ¶rmaks", " med ", "kammar", "avvikande", "fÃ–rlopp", "sinusrytm", "el-axel", "sÃ„nkning", "rytm", "sÃ…som", "inget")): return "swedish"
    if any(k in r for k in ("sinus rhythm", " with ", "normal ecg", "abnormal", "atrial", "left ", "right ")): return "english"
    if any(k in r for k in ("sinusrhythmus", "lagetyp", "normales", "ekg", "vorhof", "unbest")): return "german"
    return "unknown"
df["report_lang"] = df.report.map(lang)
lg = pd.crosstab(df.report_lang, [df.split, df.human_report]).loc[:, (["val", "test"], slice(None))]
display(lg)
display(df.loc[df.report_lang == "unknown", "report"].head(8).to_frame())"""),
    md("## 5. Recording dates and devices\nThe plan's limitations section says 1989â€“1996 (the PTB-XL paper's collection period); the stored dates differ."),
    code("""yr = df.recording_date.dt.year.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 2.8))
ax.bar(yr.index, yr.values, color=SEQ_BLUE[3], width=0.8)
ax.axvspan(1989, 1996.99, color="#efefef", zorder=0); ax.text(1989.1, yr.max() * 0.95, "paper: 1989â€“1996", fontsize=8, color="#666666")
ax.set_ylabel("records"); ax.set_title(f"Recording year in ptbxl_database.csv ({yr.index.min()}â€“{yr.index.max()})")
fig.tight_layout(); fig.savefig(FIG / "step04_recording_years.png", dpi=130); plt.show()
print("outside 1989-1996:", int(((df.recording_date.dt.year < 1989) | (df.recording_date.dt.year > 1996)).sum()), "records")
display(pd.crosstab(df.device, df.split).sort_values("train", ascending=False))"""),
    md("## 6. Pacemaker: technician field vs. PACE code"),
    code("""pm = pd.crosstab(df.pacemaker_flag.rename("pacemaker field says yes"), df.B_PACE.astype(bool).rename("PACE code"))
display(pm)
print("PACE code without pacemaker field:", int((df.B_PACE.astype(bool) & ~df.pacemaker_flag).sum()),
      "| pacemaker field without PACE code:", int((~df.B_PACE.astype(bool) & df.pacemaker_flag).sum()))"""),
    md("## 7. Records above 10 mV (flagged in Step 2)"),
    code("""X = P.load_signals(db)
mx = np.abs(X).max(axis=(1, 2)); big = db.index[mx > 10]
bt = df.loc[big, ["task_a", "quality_group", "static_noise", "burst_noise", "baseline_drift"]].assign(max_abs_mv=mx[mx > 10].round(1))
display(bt.sort_values("max_abs_mv", ascending=False).head(12))
print("of 25, flagged noisy:", int((bt.quality_group == "noisy").sum()), "| by class:", bt.task_a.astype(object).fillna("excl").value_counts().to_dict())
lead_of_max = pd.Series(np.array(P.LEADS)[np.abs(X[mx > 10]).max(axis=1).argmax(axis=1)]).value_counts()
print("lead holding the max:", lead_of_max.to_dict())
fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
for a, eid in zip(axes, bt.sort_values("max_abs_mv", ascending=False).index[:3]):
    i = db.index.get_loc(eid); li = np.abs(X[i]).max(axis=0).argmax()
    a.plot(np.arange(1000) / 100, X[i, :, li], color=SERIES[0], lw=1)
    a.set_title(f"ecg_id {eid} Â· lead {P.LEADS[li]} Â· max {mx[i]:.1f} mV Â· {df.loc[eid, 'quality_group']}", fontsize=9)
axes[-1].set_xlabel("seconds"); fig.tight_layout(); fig.savefig(FIG / "step04_high_amplitude.png", dpi=120); plt.show()"""),
    md("Stuck leads: a lead whose value repeats for most of the recording (e.g. ecg_id 20045 V6 pegged at ~20 mV). The Step 2 flat-lead check (std < 1 µV) misses these when the lead jumps once."),
    code("""mode_frac = np.zeros((len(X), 12), dtype=np.float32)
for i in range(len(X)):
    for l in range(12):
        _, c = np.unique(X[i, :, l], return_counts=True); mode_frac[i, l] = c.max() / 1000
stuck = pd.DataFrame(mode_frac > 0.5, index=db.index, columns=P.LEADS)
st = stuck[stuck.any(axis=1)]
st_tab = st.apply(lambda r: ",".join(r.index[r]), axis=1).rename("stuck leads").to_frame().join(
    df[["task_a", "strat_fold", "quality_group", "electrodes_problems"]])
st_tab.to_csv(QC / "step04_stuck_leads.csv")
print(len(st_tab), "records with >=1 lead holding one value for >50% of samples"); display(st_tab.head(15))"""),
    md("## Summary"),
    code("""res = pd.Series(checks, name="pass").to_frame(); res.to_csv(QC / "step04_checks.csv"); display(res)
print("ALL PASS" if res["pass"].all() else "FAILURES: " + ", ".join(res.index[~res["pass"]]))"""),
]
nb.metadata["kernelspec"] = {"name": "ptbxl", "display_name": "Python (ptbxl)", "language": "python"}
nbf.write(nb, "notebooks/04_eda.ipynb")
print("wrote notebooks/04_eda.ipynb")
