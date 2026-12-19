"""Item 12: a CV-disjoint split. Every CV (and its near-duplicates) is in exactly one partition.

Same 7,914 cleaned pairs as the paper's split (splits/splits.csv), so only the partitioning changes.
CVs whose TF-IDF cosine similarity is >= 0.95 form one group (the paper's near-duplicate rule, applied to CVs).
Test = one fold of StratifiedGroupKFold(5) over all pairs (groups = CV group, strata = label, seed 42);
validation = one fold of StratifiedGroupKFold(5) over the rest. In this dataset every CV and every job belong
to one connected graph, so CVs and jobs cannot both be disjoint without discarding pairs: jobs may recur here.

    python conference/build_cv_split.py      -> conference/splits_cv.csv + conference/splits_cv_manifest.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CV_SPLIT, LABELS, load_config, load_manifest, raw_data, sha256  # noqa: E402
from hiremind_dl.splits import near_duplicate_groups  # noqa: E402


def main():
    cfg = load_config()
    raw = raw_data(cfg)
    man = load_manifest(cfg).copy()
    texts = {}
    for r in man.itertuples():
        texts.setdefault(r.cv_id, raw[r.orig_split].resume_text.iloc[r.orig_index])
    groups, near_pairs = near_duplicate_groups(texts)
    man["cv_group"] = man.cv_id.map(groups)
    sg = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, te = next(sg.split(man, man.label_id, groups=man.cv_group))
    rest = man.index.difference(man.index[te])
    r = man.loc[rest]
    sg2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, va = next(sg2.split(r, r.label_id, groups=r.cv_group))
    man["split"] = "train"
    man.loc[man.index[te], "split"] = "test"
    man.loc[r.index[va], "split"] = "validation"
    parts = {p: man[man.split == p] for p in ("train", "validation", "test")}
    checks = {
        "cv_group_overlap": sum(len(set(parts[a].cv_group) & set(parts[b].cv_group))
                                for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]),
        "cv_overlap_train_test": len(set(parts["train"].cv_id) & set(parts["test"].cv_id)),
        "cv_overlap_train_validation": len(set(parts["train"].cv_id) & set(parts["validation"].cv_id)),
        "job_overlap_train_test": len(set(parts["train"].job_id) & set(parts["test"].job_id)),
        "test_jobs": int(parts["test"].job_id.nunique()),
        "pair_overlap": len(set(parts["train"].pair_id) & set(parts["test"].pair_id)),
        "near_duplicate_cv_pairs": len(near_pairs),
    }
    assert checks["cv_group_overlap"] == 0 and checks["pair_overlap"] == 0
    cols = ["row_uid", "orig_split", "orig_index", "split", "cv_id", "cv_group", "job_id", "job_group", "pair_id",
            "label", "label_id"]
    man = man.sort_values(["split", "orig_split", "orig_index"], key=lambda s: s.map(
        {"train": 0, "validation": 1, "test": 2}) if s.name == "split" else s)
    man[cols].to_csv(CV_SPLIT, index=False)
    info = {"rows": {p: int(len(d)) for p, d in parts.items()},
            "cvs": {p: int(d.cv_id.nunique()) for p, d in parts.items()},
            "jobs": {p: int(d.job_id.nunique()) for p, d in parts.items()},
            "class_counts": {p: {LABELS[i]: int((d.label_id == i).sum()) for i in range(3)} for p, d in parts.items()},
            "checks": checks, "sha256": sha256(CV_SPLIT), "rule": __doc__.split("\n\n")[1]}
    (CV_SPLIT.parent / "splits_cv_manifest.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
