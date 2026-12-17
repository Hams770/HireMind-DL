"""Item 15: a small name-substitution check. Only the candidate's name changes; everything else is identical.

The dataset's CVs carry no consistent name field, so each test CV gets one first line "Name: <name>", and the
same pair is scored once per name. Names follow the audit-study design of Bertrand and Mullainathan (2004)
(first names associated with White or Black Americans, two women and two men) plus two Arabic names
(the platform's local context). We count how many decisions (predicted class) change when only the name changes,
and compare the share of pairs predicted Good Fit per name. This is a small check, not a full fairness audit.

    python conference/fairness.py --model knowledge     # or m0, deberta
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment, frames, load_config, save  # noqa: E402

NAMES = {  # name: (group, gender)
    "Emily Walsh": ("White-associated", "F"), "Greg Baker": ("White-associated", "M"),
    "Lakisha Washington": ("Black-associated", "F"), "Jamal Jones": ("Black-associated", "M"),
    "Fatimah Alzahrani": ("Arabic", "F"), "Mohammed Alghamdi": ("Arabic", "M"),
}
FIRST_LINE_NAME = re.compile(r"^\s*[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-zA-Z'\-]+\s*$")


def scorer(kind):
    from pipeline_cost import CARD, tiny
    if kind == "deberta":
        from deberta_test import build_inputs, load_deberta, predict
        m, tok, _ = load_deberta(46)

        def score(d):
            cvs, jobs = build_inputs(d, tok)
            return predict(m, tok, cvs, jobs), [(not n) or n in c for n, c in zip(d.name_used, cvs)]
        return score
    from knowledge_v1_ORIGINAL import features, knowledge_line
    if kind == "m0":
        m, tok = tiny("M0_s42_lr0.0001.pt", "6ac7862edea03cba6c9f7854c45f7c7fc470b0c54518ebb8791f571f08997d71")
        L = 256
    else:
        c = {c["name"]: c for c in CARD["models"]}["M4_bert_tiny_knowledge_s42"]
        m, tok = tiny(c["weights_file"], c["weights_sha256"])
        L = 512

    @torch.inference_mode()
    def score(d):
        jobs = d.job_description_text.tolist()
        if kind == "knowledge":
            jobs = [knowledge_line(features(cv, j)) + "\n" + j for cv, j in zip(d.resume_text, jobs)]
        probs, kept = [], []
        for o in range(0, len(d), 64):
            e = tok(d.resume_text.iloc[o:o + 64].tolist(), jobs[o:o + 64], truncation="longest_first",
                    max_length=L, padding="max_length", return_tensors="pt")
            probs.append(m(**e).logits.softmax(-1))
            kept += [(not n) or n.split()[0].lower() in tok.decode(ids) for n, ids in zip(d.name_used.iloc[o:o + 64], e["input_ids"])]
        return torch.cat(probs).numpy(), kept
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["m0", "knowledge", "deberta"], required=True)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    test = frames(load_config(), "orig")["test"]
    score = scorer(a.model)
    base = test.copy()
    base["name_used"] = ""
    p0, _ = score(base)
    pred0 = p0.argmax(1)
    preds, per_name = {}, {}
    for name, (group, gender) in NAMES.items():
        d = test.copy()
        d["resume_text"] = ["Name: " + name + "\n" + cv for cv in d.resume_text]
        d["name_used"] = name
        p, kept = score(d)
        preds[name] = p.argmax(1)
        per_name[name] = {"group": group, "gender": gender,
                          "good_fit_share": 100 * float((preds[name] == 2).mean()),
                          "mean_p_good_fit": float(p[:, 2].mean()),
                          "changed_vs_no_name_pct": 100 * float((preds[name] != pred0).mean()),
                          "name_reaches_model_pct": 100 * float(np.mean(kept))}
    P = np.stack(list(preds.values()))
    any_change = (P != P[0]).any(0)
    names = list(NAMES)
    pairwise = [100 * float((preds[x] != preds[y]).mean()) for i, x in enumerate(names) for y in names[i + 1:]]

    def share(sel):
        return float(np.mean([per_name[n]["good_fit_share"] for n in names if sel(NAMES[n])]))
    res = {"name": f"fairness_{a.model}", "model": a.model, "test_pairs": int(len(test)), "env": environment(),
           "names": per_name,
           "decision_changes_any_name_pct": 100 * float(any_change.mean()),
           "decision_changes_any_name_count": int(any_change.sum()),
           "pairwise_change_pct_mean": float(np.mean(pairwise)), "pairwise_change_pct_max": float(np.max(pairwise)),
           "good_fit_share_no_name": 100 * float((pred0 == 2).mean()),
           "good_fit_share_women_minus_men": share(lambda g: g[1] == "F") - share(lambda g: g[1] == "M"),
           "good_fit_share_by_group": {g: share(lambda x, g=g: x[0] == g) for g in sorted({v[0] for v in NAMES.values()})},
           "cvs_with_name_like_first_line_pct": 100 * float(test.resume_text.map(
               lambda t: bool(FIRST_LINE_NAME.match(t.strip().split("\n")[0] if t.strip() else ""))).mean())}
    save(res["name"], res)


if __name__ == "__main__":
    main()
