"""Collect every conference run into conference/results/ (JSON + Markdown). Mean +- sample SD over seeds.

    python conference/summary.py <folder with the runs' JSON files (searched recursively)>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DL = Path(__file__).resolve().parents[1]
RES = DL / "conference" / "results"
KEYS = ["accuracy", "macro_f1", "good_fit_recall", "good_fit_precision", "potential_fit_recall", "no_fit_recall"]


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, "n": len(xs)}


def paper_rows():
    """The paper's frozen M0/M1/M2 test results (seeds 42-44, Tesla T4), recomputed from the confusion matrices."""
    conf = json.loads((DL / "assignment_4/results/confusions.json").read_text())
    sys.path.insert(0, str(DL / "conference"))
    from common import metrics
    rows = []
    for k, cm in conf.items():
        model, s = k.split("_s")
        cm = np.array(cm)
        y = np.repeat([0, 1, 2], cm.sum(1))
        pred = np.concatenate([np.repeat([0, 1, 2], cm[i]) for i in range(3)])
        rows.append({"name": f"paper_{model}_s{s}", "kind": f"paper_{model}", "split": "orig", "seed": int(s),
                     "max_len": 256, "test": metrics(y, pred)})
    return rows


def line(label, group, part):
    vals = {k: ms([r[part][k] for r in group if part in r]) for k in KEYS}
    if vals["accuracy"] is None:
        return None
    seeds = sorted(r.get("seed") for r in group if r.get("seed") is not None)
    cell = lambda v: "–" if v is None else (f"{v['mean']:.2f} ± {v['sd']:.2f}" if v["n"] > 1 else f"{v['mean']:.2f}")
    return {"model": label, "seeds": seeds, **{k: vals[k] for k in KEYS},
            "md": f"| {label} | {','.join(map(str, seeds)) or '–'} | " + " | ".join(cell(vals[k]) for k in KEYS) + " |"}


def main():
    runs = [json.loads(p.read_text()) for p in Path(sys.argv[1]).rglob("*.json")]
    runs = [r for r in runs if "name" in r] + paper_rows()
    by = {}
    for r in runs:
        by.setdefault(r["name"], r)  # one record per run name
    runs = list(by.values())
    RES.mkdir(parents=True, exist_ok=True)
    out, md = {"runs": runs}, ["# Conference runs (IntelliSecAI 2027 revision)", "",
                               "All numbers in %, mean ± sample SD over the seeds listed. GF = Good Fit.", ""]
    head = "| Model | Seeds | Accuracy | Macro-F1 | GF recall | GF precision | Potential recall | No Fit recall |\n|---|---|---|---|---|---|---|---|"

    def pick(split, kind, max_len=None, seeds=None):
        return [r for r in runs if r.get("split") == split and r.get("kind") == kind
                and (max_len is None or r.get("max_len") == max_len) and (seeds is None or r.get("seed") in seeds)]

    def int8(group):
        return [{"seed": r["seed"], "test": r["int8_test"], "validation": r["int8_validation"]} for r in group if "int8_test" in r]

    s3, s8 = [42, 43, 44], list(range(42, 50))
    for split, title in (("orig", "Paper split (job-disjoint), test 1,759 pairs"),
                         ("cv", "CV-disjoint split (item 12)")):
        for part in ("test", "validation"):
            rows = []
            b = next((r for r in runs if r["name"] == f"baselines_{split}"), None)
            if b:
                rows.append(line("Always No Fit", [{"test": b["majority_test"], "validation": b["majority_validation"]}], part))
                rows.append(line("TF-IDF + logistic regression", [{"test": b["tfidf_lr_test"], "validation": b["tfidf_lr_validation"]}], part))
            if split == "orig":
                if part == "test":
                    for k in ("M0", "M1", "M2"):
                        rows.append(line(f"{k} BERT-Tiny 256 (paper, GPU)", pick("orig", f"paper_{k}"), part))
                m0_8 = pick("orig", "paper_M0") + pick("orig", "M0", 256, s8)
                rows.append(line("M0 BERT-Tiny 256, seeds 42-49 (42-44 paper GPU, 45-49 CPU)", m0_8, part) if part == "test" else None)
                rows.append(line("M0 BERT-Tiny 512", pick("orig", "M0", 512, s3), part))
                rows.append(line("M0 BERT-Tiny 512", pick("orig", "M0", 512, s8), part))
                rows.append(line("BERT-Tiny + knowledge 512", pick("orig", "knowledge", 512, s3), part))
                rows.append(line("BERT-Tiny + knowledge 512", pick("orig", "knowledge", 512, s8), part))
                rows.append(line("BERT-Tiny + knowledge 512, INT8", int8(pick("orig", "knowledge", 512, s8)), part))
                rows.append(line("DeBERTa-v3-small + knowledge + evidence", pick("orig", "deberta", None, s3), part))
                rows.append(line("DeBERTa-v3-small + knowledge + evidence", pick("orig", "deberta", None, s8), part))
            else:
                rows.append(line("Teacher BERT-base 256", pick("cv", "teacher"), part))
                rows.append(line("M0 BERT-Tiny 256", pick("cv", "M0", 256), part))
                rows.append(line("M1 BERT-Tiny 256 distilled", pick("cv", "M1", 256), part))
                rows.append(line("M2 = M1 INT8", int8(pick("cv", "M1", 256)), part))
                rows.append(line("BERT-Tiny + knowledge 512", pick("cv", "knowledge", 512), part))
                rows.append(line("BERT-Tiny + knowledge 512, INT8", int8(pick("cv", "knowledge", 512)), part))
            rows = [r for r in rows if r]
            out[f"table_{split}_{part}"] = [{k: v for k, v in r.items() if k != "md"} for r in rows]
            md += [f"## {title}: {part}", "", head] + [r["md"] for r in rows] + [""]
    man = DL / "conference" / "splits_cv_manifest.json"
    if man.exists():
        out["cv_split"] = json.loads(man.read_text())
        md += ["## CV-disjoint split", "", "```json", json.dumps(out["cv_split"]["rows"]), json.dumps(out["cv_split"]["checks"]), "```", ""]
    pipe = [r for r in runs if r["name"].startswith("pipeline_")]
    if pipe:
        md += ["## Full pipeline cost (1 CPU thread, batch 1, median ms per pair)", "",
               "| Model | Size MB | Input building | Tokenization | Model only | Full pipeline | Peak process MiB |", "|---|---|---|---|---|---|---|"]
        for r in sorted(pipe, key=lambda r: r["name"]):
            t = r["timing"]
            md.append(f"| {r['model']} | {r['size_MB']:.2f} | {t['input_building_ms']['median_ms']:.2f} | {t['tokenization_ms']['median_ms']:.2f} | "
                      f"{t['model_only_ms']['median_ms']:.2f} | {t['full_pipeline_ms']['median_ms']:.2f} | {r['peak_process_MiB']:.0f} |")
        md += [""]
        out["pipeline"] = pipe
    fair = [r for r in runs if r["name"].startswith("fairness_")]
    if fair:
        md += ["## Name substitution (test, only the name changes)", "",
               "| Model | Decisions changed by any name | Mean pairwise change | GF share women − men | GF share by group |", "|---|---|---|---|---|"]
        for r in sorted(fair, key=lambda r: r["name"]):
            md.append(f"| {r['model']} | {r['decision_changes_any_name_pct']:.2f}% ({r['decision_changes_any_name_count']}) | "
                      f"{r['pairwise_change_pct_mean']:.2f}% | {r['good_fit_share_women_minus_men']:+.2f} | "
                      + ", ".join(f"{g} {v:.2f}" for g, v in r["good_fit_share_by_group"].items()) + " |")
        out["fairness"] = fair
    (RES / "conference_results.json").write_text(json.dumps(out, indent=2, default=float))
    (RES / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
