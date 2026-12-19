"""Items 1, 9, 13: the always-No-Fit (majority) baseline and TF-IDF + logistic regression, on validation and test.

TF-IDF settings are exactly those of the Item 2 notebook (assignment_2/notebooks/HireMind_M0_Baseline.ipynb, cell 15):
word 1-2-grams, 50,000 features, sublinear tf, CV + " [SEP] " + job, LogisticRegression(max_iter=3000, random_state=42).
Fitted on training rows only; nothing is tuned on test.

    python conference/baselines.py --split orig     # the paper's job-disjoint split
    python conference/baselines.py --split cv       # the CV-disjoint split (item 12)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment, frames, load_config, metrics, save  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["orig", "cv"], required=True)
    a = ap.parse_args()
    f = frames(load_config(), a.split)
    tr = f["train"]
    majority = int(tr.label_id.mode()[0])
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)
    xtr = vec.fit_transform(tr.resume_text + " [SEP] " + tr.job_description_text)
    lr = LogisticRegression(max_iter=3000, random_state=42).fit(xtr, tr.label_id)
    out = {"name": f"baselines_{a.split}", "split": a.split, "majority_class": majority, "env": environment()}
    for p in ("validation", "test"):
        d = f[p]
        out[f"majority_{p}"] = metrics(d.label_id, np.full(len(d), majority))
        out[f"tfidf_lr_{p}"] = metrics(d.label_id, lr.predict(vec.transform(d.resume_text + " [SEP] " + d.job_description_text)))
    save(f"baselines_{a.split}", out)


if __name__ == "__main__":
    main()
