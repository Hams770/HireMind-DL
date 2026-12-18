"""Write every number of the conference paper from the result files (so paper, README and poster agree).

    python conference/paper/make_numbers.py [conference/results/conference_results.json]

Outputs conference/paper/numbers.tex (macros) and tab_*.tex (table bodies). A missing result prints as "??".
Sources: conference runs (this branch's workflow), assignment_4/results (frozen paper test results),
assignment_3/item3_evidence (validation, ablations, benchmark), Senior-2 label review summary (via the paper text).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DL = Path(__file__).resolve().parents[2]
P = DL / "conference" / "paper"
sys.path.insert(0, str(DL / "conference"))
from common import metrics  # noqa: E402

res_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DL / "conference/results/conference_results.json"
RUNS = json.loads(res_file.read_text())["runs"] if res_file.exists() else []
S3, S8 = [42, 43, 44], list(range(42, 50))
Q = "??"


def paper_runs():
    conf = json.loads((DL / "assignment_4/results/confusions.json").read_text())
    val = pd.read_csv(DL / "assignment_3/item3_evidence/reports/validation/per_seed.csv")
    val = val[val.variant.isin(["fp32", "both"])]
    vname = {("M0", "fp32"): "M0", ("M1", "fp32"): "M1", ("M1", "both"): "M2"}
    vmap = {(vname[(r.kind, r.variant)], int(r.seed)): {"accuracy": r.accuracy, "macro_f1": r.macro_f1,
            "good_fit_recall": r.good_fit_recall} for r in val.itertuples()}
    out = []
    for k, cm in conf.items():
        m, s = k.split("_s")
        cm = np.array(cm)
        y = np.repeat([0, 1, 2], cm.sum(1))
        pr = np.concatenate([np.repeat([0, 1, 2], cm[i]) for i in range(3)])
        out.append({"kind": f"paper_{m}", "split": "orig", "seed": int(s), "max_len": 256, "test": metrics(y, pr),
                    "validation": vmap[(m, int(s))]})
    return out


ALL = [r for r in RUNS if not r.get("kind", "").startswith("paper_")] + paper_runs()


def group(split, kind, max_len=None, seeds=None, int8=False):
    g = [r for r in ALL if r.get("split") == split and r.get("kind") == kind
         and (max_len is None or r.get("max_len") == max_len) and (seeds is None or r.get("seed") in seeds)]
    if int8:
        g = [{"seed": r["seed"], "test": r["int8_test"], "validation": r["int8_validation"]} for r in g if "int8_test" in r]
    return g


def stat(g, part, key):
    xs = [r[part][key] for r in g if part in r]
    if not xs:
        return None
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else None), len(xs)


def f(v, sd=True):
    if v is None:
        return Q
    m, s, n = v
    return f"{m:.2f}" if (s is None or not sd) else f"{m:.2f}$\\pm${s:.2f}"


def merged_m0_8():
    return group("orig", "paper_M0") + group("orig", "M0", 256, S8)


def base(split, part, key, which):
    b = next((r for r in RUNS if r.get("name") == f"baselines_{split}"), None)
    return (b[f"{which}_{part}"][key], None, 1) if b else None


macros = {}


def mac(name, val):
    macros[name] = val


# ---------- main table: paper split, test, matched seeds 42-44 ----------
rows_main = [
    ("Always No Fit", lambda p, k: base("orig", p, k, "majority"), "--", "--", "--"),
    ("TF-IDF + logistic regression", lambda p, k: base("orig", p, k, "tfidf_lr"), "--", "--", "--"),
    ("M0 BERT-Tiny, 256", lambda p, k: stat(group("orig", "paper_M0"), p, k), "4.4", "17.6", "M0L"),
    ("M1 distilled, 256", lambda p, k: stat(group("orig", "paper_M1"), p, k), "4.4", "17.6", "M1L"),
    ("M2 = M1 INT8, 256", lambda p, k: stat(group("orig", "paper_M2"), p, k), "4.4", "4.7", "M2L"),
    ("M0 BERT-Tiny, 512", lambda p, k: stat(group("orig", "M0", 512, S3), p, k), "4.4", "17.6", "--"),
    ("BERT-Tiny + knowledge, 512", lambda p, k: stat(group("orig", "knowledge", 512, S3), p, k), "4.4", "17.6", "KL"),
    ("\\quad + INT8", lambda p, k: stat(group("orig", "knowledge", 512, S3, int8=True), p, k), "4.4", "QS", "KQL"),
    ("DeBERTa-v3-small + kn.\\ + ev.", lambda p, k: stat(group("orig", "deberta", None, S3), p, k), "142", "DS", "DL"),
]
pipe = {r["model"]: r for r in RUNS if r.get("name", "").startswith("pipeline_")}


def pipe_ms(model, key="full_pipeline_ms"):
    r = pipe.get(model)
    return f"{r['timing'][key]['median_ms']:.1f}" if r else Q


lat = {"M0L": Q, "M1L": "--", "M2L": "--", "KL": pipe_ms("knowledge_fp32"), "KQL": pipe_ms("knowledge_int8"), "DL": pipe_ms("deberta_fp32")}
lat["M0L"] = pipe_ms("m0_fp32")
size_q = f"{pipe['knowledge_int8']['size_MB']:.1f}" if "knowledge_int8" in pipe else Q
lines = []
for label, fn, params, size, lk in rows_main:
    cells = [f(fn("test", "accuracy")), f(fn("test", "macro_f1")), f(fn("test", "good_fit_recall")),
             f(fn("test", "good_fit_precision"))]
    size = size_q if size == "QS" else size
    if size == "DS":
        size = f"{pipe['deberta_fp32']['size_MB']:.0f}" if "deberta_fp32" in pipe else Q
    lines.append(f"{label} & " + " & ".join(cells) + f" & {params} & {size} & {lat.get(lk, '--')} \\\\")
(P / "tab_main.tex").write_text("\n".join(lines) + "\n")
(P / "tab_main_top.tex").write_text("\n".join(lines[:5]) + "\n")
(P / "tab_main_bottom.tex").write_text("\n".join(lines[5:]) + "\n")

# ---------- 8 seeds ----------
rows8 = [
    ("M0 BERT-Tiny, 256$^{a}$", merged_m0_8()),
    ("M0 BERT-Tiny, 512", group("orig", "M0", 512, S8)),
    ("BERT-Tiny + knowledge, 512", group("orig", "knowledge", 512, S8)),
    ("\\quad + INT8", group("orig", "knowledge", 512, S8, int8=True)),
    ("DeBERTa-v3-small + kn.\\ + ev.", group("orig", "deberta", None, S8)),
]
lines = []
for label, g in rows8:
    lines.append(f"{label} & " + " & ".join(f(stat(g, p, k)) for p, k in
                 [("validation", "macro_f1"), ("test", "accuracy"), ("test", "macro_f1"), ("test", "good_fit_recall")]) + " \\\\")
(P / "tab_seeds8.tex").write_text("\n".join(lines) + "\n")

# ---------- CV-disjoint split ----------
rows_cv = [
    ("Always No Fit", lambda p, k: base("cv", p, k, "majority")),
    ("TF-IDF + logistic regression", lambda p, k: base("cv", p, k, "tfidf_lr")),
    ("Teacher BERT-base, 256 (seed 42)", lambda p, k: stat(group("cv", "teacher"), p, k)),
    ("M0 BERT-Tiny, 256", lambda p, k: stat(group("cv", "M0", 256), p, k)),
    ("M1 distilled, 256", lambda p, k: stat(group("cv", "M1", 256), p, k)),
    ("M2 = M1 INT8, 256", lambda p, k: stat(group("cv", "M1", 256, int8=True), p, k)),
    ("BERT-Tiny + knowledge, 512", lambda p, k: stat(group("cv", "knowledge", 512), p, k)),
    ("\\quad + INT8", lambda p, k: stat(group("cv", "knowledge", 512, int8=True), p, k)),
    ("DeBERTa-v3-small + kn.\\ + ev., 512", lambda p, k: stat(group("cv", "deberta"), p, k)),
]
lines = []
for label, fn in rows_cv:
    lines.append(f"{label} & " + " & ".join(f(fn(p, k)) for p, k in
                 [("validation", "macro_f1"), ("test", "accuracy"), ("test", "macro_f1"), ("test", "good_fit_recall")]) + " \\\\")
(P / "tab_cv.tex").write_text("\n".join(lines) + "\n")

# ---------- cost ----------
names = {"m0_fp32": "M0 BERT-Tiny, 256", "knowledge_fp32": "BERT-Tiny + knowledge, 512",
         "knowledge_int8": "\\quad + INT8", "deberta_fp32": "DeBERTa-v3-small + kn.\\ + ev."}
lines = []
for k, label in names.items():
    r = pipe.get(k)
    if not r:
        lines.append(f"{label} & {Q} & {Q} & {Q} & {Q} & {Q} \\\\")
        continue
    t = r["timing"]
    lines.append(f"{label} & {r['size_MB']:.1f} & {t['input_building_ms']['median_ms']:.1f} & {t['tokenization_ms']['median_ms']:.1f} & "
                 f"{t['model_only_ms']['median_ms']:.1f} & {t['full_pipeline_ms']['median_ms']:.1f} \\\\")
(P / "tab_cost.tex").write_text("\n".join(lines) + "\n")

# ---------- fairness ----------
fair = {r["model"]: r for r in RUNS if r.get("name", "").startswith("fairness_")}
lines = []
for k, label in (("m0", "M0 BERT-Tiny, 256"), ("knowledge", "BERT-Tiny + knowledge, 512"), ("deberta", "DeBERTa-v3-small + kn.\\ + ev.")):
    r = fair.get(k)
    if not r:
        lines.append(f"{label} & {Q} & {Q} & {Q} & {Q} & {Q} & {Q} \\\\")
        continue
    g = r["good_fit_share_by_group"]
    reach = min(v["name_reaches_model_pct"] for v in r["names"].values())
    lines.append(f"{label} & {r['decision_changes_any_name_pct']:.1f} & {r['pairwise_change_pct_mean']:.1f} & "
                 f"{r['good_fit_share_women_minus_men']:+.1f} & {g['White-associated']:.1f} & {g['Black-associated']:.1f} & {g['Arabic']:.1f} \\\\")
    tag = {"m0": "MZero", "knowledge": "Knowledge", "deberta": "Deberta"}[k]
    mac(f"Fair{tag}Any", f"{r['decision_changes_any_name_pct']:.1f}")
    mac(f"Fair{tag}Reach", f"{reach:.0f}")
(P / "tab_fair.tex").write_text("\n".join(lines) + "\n")

# ---------- drop rows whose results are all missing ----------
for fn in ("tab_main.tex", "tab_seeds8.tex", "tab_cv.tex", "tab_cost.tex", "tab_fair.tex"):
    rows = (P / fn).read_text().strip().split("\n")
    keep = [r for r in rows if not all(c.strip().rstrip("\\ ").strip() in ("??", "--") for c in r.split("&")[1:])]
    (P / fn).write_text("\n".join(keep) + "\n")

# ---------- macros used in the text ----------
def mm(v, sd=True):
    return f(v, sd)


mac("MajAcc", f(base("orig", "test", "accuracy", "majority"), False))
mac("MajF", f(base("orig", "test", "macro_f1", "majority"), False))
mac("TfTestF", f(base("orig", "test", "macro_f1", "tfidf_lr"), False))
mac("TfValF", f(base("orig", "validation", "macro_f1", "tfidf_lr"), False))
mac("CvTfF", f(base("cv", "test", "macro_f1", "tfidf_lr"), False))
mac("TfTestAcc", f(base("orig", "test", "accuracy", "tfidf_lr"), False))
for tag, g in (("MZero", group("orig", "paper_M0")), ("MOne", group("orig", "paper_M1")), ("MTwo", group("orig", "paper_M2")),
               ("KnThree", group("orig", "knowledge", 512, S3)), ("KnEight", group("orig", "knowledge", 512, S8)),
               ("KnQEight", group("orig", "knowledge", 512, S8, int8=True)), ("KnQThree", group("orig", "knowledge", 512, S3, int8=True)),
               ("DbThree", group("orig", "deberta", None, S3)), ("DbEight", group("orig", "deberta", None, S8)),
               ("MZeroEight", merged_m0_8()), ("LongThree", group("orig", "M0", 512, S3)), ("LongEight", group("orig", "M0", 512, S8)),
               ("CvMZero", group("cv", "M0", 256)), ("CvMOne", group("cv", "M1", 256)), ("CvMTwo", group("cv", "M1", 256, int8=True)),
               ("CvKn", group("cv", "knowledge", 512)), ("CvDb", group("cv", "deberta")), ("CvKnQ", group("cv", "knowledge", 512, int8=True)), ("CvTeacher", group("cv", "teacher"))):
    for key, short in (("accuracy", "Acc"), ("macro_f1", "F"), ("good_fit_recall", "GF")):
        mac(f"{tag}{short}", f(stat(g, "test", key), False))
        mac(f"{tag}{short}SD", f(stat(g, "test", key)))
    mac(f"{tag}ValF", f(stat(g, "validation", "macro_f1"), False))
db = {r["seed"]: r for r in group("orig", "deberta")}
if 46 in db:
    mac("DbSFourSixGF", f"{db[46]['test']['good_fit_recall']:.2f}")
kn = {r["seed"]: r for r in group("orig", "knowledge", 512)}
if 42 in kn:
    mac("KnSFourTwoGF", f"{kn[42]['test']['good_fit_recall']:.2f}")
    mac("KnSFourTwoValAcc", f"{kn[42]['validation']['accuracy']:.2f}")
if "knowledge_fp32" in pipe and "deberta_fp32" in pipe:
    kf, dfp = pipe["knowledge_fp32"]["timing"], pipe["deberta_fp32"]["timing"]
    mac("SpeedFull", f"{dfp['full_pipeline_ms']['median_ms'] / kf['full_pipeline_ms']['median_ms']:.0f}")
    mac("SpeedModel", f"{dfp['model_only_ms']['median_ms'] / kf['model_only_ms']['median_ms']:.0f}")
    mac("KnFullMs", f"{kf['full_pipeline_ms']['median_ms']:.1f}")
    mac("KnModelMs", f"{kf['model_only_ms']['median_ms']:.1f}")
    mac("KnBuildMs", f"{kf['input_building_ms']['median_ms']:.1f}")
    mac("DbFullMs", f"{dfp['full_pipeline_ms']['median_ms']:.0f}")
if "knowledge_int8" in pipe:
    q = pipe["knowledge_int8"]
    mac("KnQFullMs", f"{q['timing']['full_pipeline_ms']['median_ms']:.1f}")
    mac("KnQModelMs", f"{q['timing']['model_only_ms']['median_ms']:.1f}")
    mac("KnQSize", f"{q['size_MB']:.1f}")
    if "deberta_fp32" in pipe:
        mac("SpeedFullQ", f"{pipe['deberta_fp32']['timing']['full_pipeline_ms']['median_ms'] / q['timing']['full_pipeline_ms']['median_ms']:.0f}")
    mac("PeakLow", f"{min(r['peak_process_MiB'] for r in pipe.values()) * 2**20 / 1e9:.1f}")
    mac("PeakHigh", f"{max(r['peak_process_MiB'] for r in pipe.values()) * 2**20 / 1e9:.1f}")
    mac("KnSize", f"{pipe['knowledge_fp32']['size_MB']:.2f}" if "knowledge_fp32" in pipe else Q)
    mac("PipeCPU", str(q["env"].get("cpu", "")).replace("_", " "))
cvman = DL / "conference" / "splits_cv_manifest.json"
if not cvman.exists() and res_file.exists():
    cvman = res_file.parent / "splits_cv_manifest.json"
if cvman.exists():
    c = json.loads(cvman.read_text())
    for p, n in (("train", "Tr"), ("validation", "Va"), ("test", "Te")):
        mac(f"Cv{n}Rows", f"{c['rows'][p]:,}")
        mac(f"Cv{n}CVs", f"{c['cvs'][p]:,}")
    mac("CvTestJobsSeen", f"{c['checks']['job_overlap_train_test']:,}")
    mac("CvTestJobs", f"{c['checks']['test_jobs']:,}")
# paper benchmark memory (item 6): mean of the nine runs in the paper's benchmark table
ps = pd.read_csv(DL / "assignment_4/results/per_seed.csv")
mac("PaperMemGB", f"{ps.peak_process_MiB.mean() * 2**20 / 1e9:.2f}")
mac("PaperMemMiB", f"{ps.peak_process_MiB.mean():,.0f}")
out = ["% Generated by conference/paper/make_numbers.py; do not edit by hand."]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
(P / "numbers.tex").write_text("\n".join(out) + "\n")
print(f"{len(macros)} macros, {len(RUNS)} runs")
missing = [k for k, v in macros.items() if Q in v]
print("missing:", missing)

# ---------- the same numbers for the README (item 20) ----------
def md_rows(tex):
    out = []
    for line in tex.strip().split("\n"):
        cells = [c.strip().replace("$\\pm$", " ± ").replace("\\quad ", "&nbsp;&nbsp;").replace("kn.\\ + ev.", "knowledge + evidence")
                 .replace("$^{a}$", "") for c in line.rstrip("\\ ").split("&")]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


readme = ["<!-- generated by conference/paper/make_numbers.py from conference_results.json -->",
          "**Original split, held-out test (1,759 pairs), seeds 42–44, mean ± SD (%).**", "",
          "| Model | Accuracy | Macro-F1 | GF recall | GF precision | Params (M) | Size (MB) | Full pipeline CPU (ms) |",
          "|---|---|---|---|---|---|---|---|", md_rows((P / "tab_main.tex").read_text()), "",
          "**Eight seeds (42–49), mean ± SD (%).**", "",
          "| Model | Val. macro-F1 | Test accuracy | Test macro-F1 | Test GF recall |", "|---|---|---|---|---|",
          md_rows((P / "tab_seeds8.tex").read_text()), "",
          "**CV-disjoint split (no CV in two partitions), seeds 42–44, mean ± SD (%).**", "",
          "| Model | Val. macro-F1 | Test accuracy | Test macro-F1 | Test GF recall |", "|---|---|---|---|---|",
          md_rows((P / "tab_cv.tex").read_text()), "",
          "**Full-pipeline CPU cost (1 thread, batch 1, median ms).**", "",
          "| Model | Size (MB) | Build input | Tokenize | Model | Full pipeline |", "|---|---|---|---|---|---|",
          md_rows((P / "tab_cost.tex").read_text()), "",
          "**Name-substitution check on the 1,759 test pairs (%).**", "",
          "| Model | Decisions changed by any name | Mean pairwise change | GF share women − men | GF share White-assoc. | GF share Black-assoc. | GF share Arabic |",
          "|---|---|---|---|---|---|---|", md_rows((P / "tab_fair.tex").read_text())]
(P / "readme_results.md").write_text("\n".join(readme) + "\n")

# table bodies as macros (an \input inside a tabular breaks \midrule)
tabs = {"TabMainTop": "tab_main_top", "TabMainBottom": "tab_main_bottom", "TabSeedsEight": "tab_seeds8",
        "TabCv": "tab_cv", "TabCost": "tab_cost", "TabFair": "tab_fair"}
(P / "tables.tex").write_text("% Generated by make_numbers.py\n" + "".join(
    f"\\newcommand{{\\{m}}}{{%\n{(P / (f + '.tex')).read_text()}}}\n" for m, f in tabs.items()))
