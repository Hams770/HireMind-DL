"""Shared helpers for the conference runs (IntelliSecAI 2027 revision).

Everything here reuses the frozen code of this repository (src/hiremind_dl) and the platform's own input code
from the Senior Project II repository (backend/app/fit_input), so the models see the same inputs as in the paper
and in the platform. No CV or job text is ever written to disk: only IDs, labels, predictions and metrics.

Environment:
    SENIOR2   path to a clone of github.com/Hams770/Senior-2 (default: ../Senior-2)
    CONF_OUT  output folder (default: conference/out)
    HIREMIND_MAX_LEN  256 (paper models) or 512 (extension models); read by hiremind_dl at import time
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DL = Path(__file__).resolve().parents[1]
S2 = Path(os.environ.get("SENIOR2", DL.parent / "Senior-2")).resolve()
sys.path.insert(0, str(DL / "src"))
sys.path.insert(0, str(S2 / "backend" / "app" / "fit_input"))

from hiremind_dl import LABELS, load_config  # noqa: E402
from hiremind_dl.data import download_raw, load_manifest, read_raw, split_frame  # noqa: E402
from hiremind_dl.splits import text_id  # noqa: E402

OUT = Path(os.environ.get("CONF_OUT", DL / "conference" / "out"))
CV_SPLIT = Path(os.environ.get("CV_SPLIT", DL / "conference" / "splits_cv.csv"))
SEEDS8 = [42, 43, 44, 45, 46, 47, 48, 49]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def raw_data(cfg):
    return {p: read_raw(download_raw(cfg, p)) for p in ("train", "test")}


def frames(cfg, split, raw=None):
    """Rows of every partition for split 'orig' (the frozen job-disjoint split of the paper) or 'cv' (CV-disjoint)."""
    raw = raw or raw_data(cfg)
    if split == "orig":
        man = load_manifest(cfg)
        rows = cfg["dataset"]["rows"]
        return {p: split_frame(raw, man, p, rows[p]) for p in ("train", "validation", "test")}
    man = pd.read_csv(CV_SPLIT)
    out = {}
    for p in ("train", "validation", "test"):
        r = man[man.split == p].reset_index(drop=True)
        parts = []
        for src in ("train", "test"):
            sel = r[r.orig_split == src]
            d = raw[src].iloc[sel.orig_index.to_numpy()].copy()
            d.index = sel.index
            parts.append(d)
        d = pd.concat(parts).sort_index().reset_index(drop=True)
        assert d.label.tolist() == r.label.tolist(), "labels differ from the CV split file"
        for k in ["row_uid", "cv_id", "job_id", "job_group", "cv_group", "label_id"]:
            d[k] = r[k].to_numpy()
        assert d.resume_text.map(text_id).tolist() == d.cv_id.tolist(), "CV text does not match cv_id"
        assert d.job_description_text.map(text_id).tolist() == d.job_id.tolist(), "job text does not match job_id"
        out[p] = d
    return out


def with_knowledge(d):
    """The platform's Knowledge v1 line in front of the job text, computed from the full texts (as in training)."""
    from knowledge_v1_ORIGINAL import features, knowledge_line
    d = d.copy()
    d["job_description_text"] = [knowledge_line(features(cv, job)) + "\n" + job
                                 for cv, job in zip(d.resume_text, d.job_description_text)]
    return d


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    m = {"rows": int(len(y)), "accuracy": 100 * tp.sum() / cm.sum(), "macro_f1": 100 * f1.mean(),
         "confusion": cm.tolist(), "predicted_share": (100 * cm.sum(0) / cm.sum()).tolist()}
    for i, c in enumerate(["no_fit", "potential_fit", "good_fit"]):
        m[f"{c}_precision"], m[f"{c}_recall"], m[f"{c}_f1"] = 100 * prec[i], 100 * rec[i], 100 * f1[i]
    return m


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    obj = {**obj, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    print(json.dumps({k: v for k, v in obj.items() if not isinstance(v, (list, dict))}, default=float), flush=True)


def environment():
    import platform
    env = {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
           "cpus": os.cpu_count()}
    try:
        import torch
        import transformers
        env.update(torch=torch.__version__, transformers=transformers.__version__)
    except ImportError:
        pass
    return env
