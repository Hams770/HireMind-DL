"""Check the numbers in the final report's added tables against the saved result files.

Covers Tables 2 (input lengths), 3 (M0 learning-rate search), 5 (per-seed test),
6 (CPU benchmark per run), 7 (per-class test) and 9 (hypotheses) of
assignment_4/paper/main.tex. Tables 1, 4 and 8 are checked by
scripts/reproduce_paper_tables.py and assignment_4/code/verify_tables.py;
Tables 10-11 by senior2_update/verify_extension.py.

Run from the repository root:  python assignment_4/code/verify_report_tables.py
Needs only numpy and pandas; no data, weights or GPU.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEX = (ROOT / "assignment_4/paper/main.tex").read_text(encoding="utf-8")
VAL = ROOT / "assignment_3/item3_evidence/reports/validation"
RES = ROOT / "assignment_4/results"
failures = []


def expect(text, what):
    if text not in TEX:
        failures.append(f"{what}: '{text}' not found in main.tex")


def f2(x):
    return f"{x:.2f}"


# Table 2: input lengths (training data audit)
tok = json.loads((ROOT / "assignment_2/results/dataset_stats.json").read_text())["tokens"]
expect(f"CV, median & {tok['cv_median']:,.0f}", "Table 2 CV median")
expect(f"Job description, median & {tok['job_median']:,.0f}", "Table 2 job median")
expect(f"CV + job pair, median & {tok['pair_median']:,.0f}", "Table 2 pair median")
expect(f"90th percentile & {tok['pair_p90']:,.0f}", "Table 2 pair p90")
expect(f"Pairs longer than 256 tokens & {tok['pct_pairs_truncated_at_256']:.0f}\\%", "Table 2 truncated")

# Table 3: M0 learning-rate search
for r in csv.DictReader(open(VAL / "M0_learning_rate_search.csv")):
    row = f"{f2(float(r['macro_f1']))}}} & \\textbf{{{f2(float(r['accuracy']))}}} & {r['best_step']}"
    plain = f"{f2(float(r['macro_f1']))} & {f2(float(r['accuracy']))} & {r['best_step']}"
    if plain not in TEX and row not in TEX:
        failures.append(f"Table 3 lr {r['lr']}: {plain}")

# Table 5: per-seed test and paired changes
test = {(r["model"], r["seed"]): r for r in csv.DictReader(open(RES / "per_seed.csv"))
        if r["variant"] in ("fp32", "both")}
for seed in ("42", "43", "44"):
    mf = " & ".join(f2(float(test[(m, seed)]["macro_f1"])) for m in ("M0", "M1", "M2"))
    gf = " & ".join(f2(float(test[(m, seed)]["good_fit_recall"])) for m in ("M0", "M1", "M2"))
    expect(f"{seed} & {mf} & {gf}", f"Table 5 seed {seed}")
pc = list(csv.DictReader(open(RES / "paired_changes.csv")))
expect(", ".join(f"${float(r['M1_minus_M0']):.2f}$" for r in pc).replace("$-", "$-"), "Table 5 M1-M0")
expect(", ".join(f"$+{float(r['M2_minus_M1']):.2f}$" for r in pc), "Table 5 M2-M1")

# Table 6: CPU benchmark per run (validation benchmark file)
for r in csv.DictReader(open(VAL / "per_seed.csv")):
    if r["variant"] not in ("fp32", "both"):
        continue
    name = "M2" if r["variant"] == "both" else r["model"]
    expect(f"{name}, seed {r['seed']} & {float(r['latency_ms']):.3f} & {float(r['iqr_ms']):.3f} & "
           f"{float(r['inclusive_ms']):.2f} & {float(r['peak_process_MiB']):.1f}", f"Table 6 {name} {r['seed']}")

# Table 7: per-class test results from the nine confusion matrices
conf = json.loads((RES / "confusions.json").read_text())
classes = ["No Fit", "Potential Fit", "Good Fit"]
for m in ("M0", "M1", "M2"):
    rec, prec, f1 = [], [], []
    for s in ("42", "43", "44"):
        c = np.array(conf[f"{m}_s{s}"], dtype=float)  # rows true, columns predicted
        r_ = np.diag(c) / c.sum(1)
        p_ = np.diag(c) / np.where(c.sum(0) == 0, 1, c.sum(0))
        f_ = np.where(r_ + p_ == 0, 0, 2 * r_ * p_ / np.where(r_ + p_ == 0, 1, r_ + p_))
        rec.append(r_), prec.append(p_), f1.append(f_)
    rec, prec, f1 = (100 * np.mean(x, 0) for x in (rec, prec, f1))
    for k, cl in enumerate(classes):
        expect(f"{cl} & {f2(rec[k])} & {f2(prec[k])} & {f2(f1[k])}", f"Table 7 {m} {cl}")

# Table 9: hypotheses
h = json.loads((RES / "hypotheses.json").read_text())
expect(f"${h['gain_points']:.2f}$ & not met", "Table 9 H1")
expect(f"{h['size_ratios'][0]:.3f} & met", "Table 9 H2 size")
expect(f"$+{-h['quality_loss_points']:.2f}$ & met", "Table 9 H2 quality")

# Data paragraph and teacher
st = json.loads((ROOT / "assignment_2/results/dataset_stats.json").read_text())
expect(f"{st['unique_pairs']:,} unique pairs", "Data unique pairs")
expect(f"{st['conflicting_rows']} rows formed", "Data conflicting rows")
teacher = json.loads((VAL / "teacher_context.json").read_text())
expect(f"{teacher['teacher_validation_macro_f1']:.2f} validation macro-F1", "Teacher macro-F1")

if failures:
    print("MISMATCH:")
    print("\n".join("  " + f for f in failures))
    sys.exit(1)
print("All added report tables (2, 3, 5, 6, 7, 9) match the result files.")
