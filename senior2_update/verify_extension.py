"""Check the paper's extension tables (Section 5.6, Tables 10-11) against the saved result files.

Recomputes accuracy, macro-F1 and per-class recall/precision from the test confusion matrices,
reads the cost file, and checks that every value printed in assignment_4/paper/main.tex matches.
Run from the repository root:  python senior2_update/verify_extension.py   (needs only numpy)
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "senior2_update/results/extension_results.json").read_text())
COST = {m["model"]: m for m in json.loads((ROOT / "senior2_update/results/cost.json").read_text())["models"]}
TEX = (ROOT / "assignment_4/paper/main.tex").read_text()
COST_NAME = {"M0, 256 tokens (this paper)": "M0, 256 tokens (paper)",
             "DeBERTa-v3-small + knowledge + evidence, D1": "DeBERTa-v3-small + knowledge + evidence, 512"}


def metrics(c):
    c = np.array(c, float)
    rec, pre = np.diag(c) / c.sum(1), np.diag(c) / c.sum(0)
    f1 = 2 * rec * pre / (rec + pre)
    return dict(acc=100 * np.trace(c) / c.sum(), mf1=100 * f1.mean(), gf_rec=100 * rec[2],
                gf_prec=100 * pre[2], pot_rec=100 * rec[1], no_rec=100 * rec[0])


def tex_row(label):
    line = next(l for l in TEX.splitlines() if l.strip().startswith(label + " &"))
    line = re.sub(r"\\textbf\{([^}]*)\}", r"\1", line).split("\\\\")[0]
    return [c.strip() for c in line.split("&")]


ok = True
print(f"{'Test (run once)':45s} {'Acc':>6} {'M-F1':>6} {'GFrec':>6} {'GFprec':>6} {'PotRec':>6} "
      f"{'Params M':>9} {'MB':>7} {'ms':>7}")
for label, rec in R["test"].items():
    m = metrics(rec["confusion"])
    c = COST[COST_NAME.get(label, label)]
    want = [f"{m['acc']:.2f}", f"{m['mf1']:.2f}", f"{m['gf_rec']:.2f}", f"{m['gf_prec']:.2f}", f"{m['pot_rec']:.2f}",
            f"{c['params'] / 1e6:.1f}", f"{c['state_MB']:.1f}", f"{c['latency_ms']:.1f}"]
    got = tex_row(label)[2:]
    print(f"{label:45s} " + " ".join(f"{v:>6}" for v in want))
    if got != want:
        ok = False
        print("   MISMATCH, paper has:", got)

print(f"\nAlways predicting No Fit on test: {100 * 857 / 1759:.2f}% accuracy")
for label, row in R["validation_means"].items():
    if label in ("columns", "source"):
        continue
    want = [str(row[0])] + [f"{v:.2f}" for v in row[1:]]
    got = tex_row(label)[1:]
    if got != want:
        ok = False
        print("validation MISMATCH", label, got, want)
print("\nAll extension table values match the result files." if ok else "\nSOME VALUES DIFFER")
raise SystemExit(0 if ok else 1)
